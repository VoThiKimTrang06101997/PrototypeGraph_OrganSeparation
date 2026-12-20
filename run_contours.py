"""Companion commands for a completed MultiOrgan117 run. Never writes old model files."""

import argparse
import re
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from organsep.checkpoint import atomic_json
from organsep.contour_figures import color, families, overview, pages, projection, stack
from organsep.contour_metrics import analyse
from organsep.contour_refiner import benchmark, evaluate_arrays, load_head, train
from organsep.ct_contours import find_native, native, processed
from organsep.multi_config import DEFAULTS, config, csvout, digest, read, sha
from organsep.multi_data import getview, manifest, verified
from organsep.multi_train import batch, best_path, load_student


def open_run(run, local, archive=False, semantic=None):
    spec = read(run / "protocol.json")
    cfg = {k: v for k, v in spec.items() if k in DEFAULTS}
    if spec.get("semantic_npz"):
        if not semantic or sha(semantic) != spec["semantic_npz"]:
            raise ValueError("Provide the matching --semantic file")
        cfg["semantic_npz"] = str(semantic)
    cfg.update(
        run=str(run),
        local=str(local),
        raw=str(local / "unused_raw"),
        archive_steps=archive,
    )
    return config(cfg)


def choose(m, run, a):
    cases = m["cases"]
    if a.scope == "saved":
        last = run / "results" / "last_inference.json"
        if not last.exists():
            raise FileNotFoundError(
                "No saved inference. Select the student workflow or CT-only mode."
            )
        info = read(last)
        sid, i, ang = info["source"]
        if sid not in cases or ang is None:
            raise ValueError("Last image has no matching CT. Select a dataset scan.")
        return [
            (
                sid,
                int(i),
                float(ang),
                run
                / "results"
                / "inference"
                / Path(info["path"]).name
                / "inference.npz",
            )
        ]
    if a.scope == "one" and a.case not in cases:
        raise ValueError("Choose a scan ID listed in dataset/manifest.json")
    if a.mode == "cached" and a.scope != "one":
        raise ValueError(
            "Use scope saved or one for cached data. Choose student, chosen or ct for batches."
        )
    spec = read(run / "protocol.json")
    out = []
    for sid, r in cases.items():
        if a.scope == "one" and sid != a.case:
            continue
        if a.scope not in ("one", "all"):
            target = "test" if a.scope == "unseen" else a.scope
            if r["split"] != target or r.get("calibration"):
                continue
        aa = spec["angles"] + (spec["unseen"] if r["split"] == "test" else [])
        i = a.view + (len(spec["angles"]) if a.scope == "unseen" else 0)
        if i < 0 or i >= len(aa):
            raise IndexError(f"No projection {i} for {sid}")
        out.append(
            (
                sid,
                i,
                aa[i],
                run / "results" / "inference" / f"{sid}_view{i:03d}" / "inference.npz",
            )
        )
    if not out:
        raise ValueError("No cases in scope")
    return out


def cached(p, m, ref=None):
    if not p.exists():
        raise FileNotFoundError(
            f"No saved inference at {p}. Choose student or ct mode."
        )
    with np.load(p, allow_pickle=False) as f:
        if f["labels"].tolist() != m["labels"] or f["enabled"].tolist() != m["enabled"]:
            raise ValueError(
                "Cached prediction uses a different channel ordering or training coverage"
            )
        if not {"target", "valid", "student_support", "student"} <= set(f.files):
            raise ValueError("Expected a labeled study inference")
        x = f["mixed"][0]
        y = f["target"]
        ok = f["valid"]
        if ref is not None:
            with np.load(ref, allow_pickle=False) as r:
                if not np.allclose(x, r["mixed"][0]) or not np.array_equal(
                    ok, r["valid"]
                ):
                    raise ValueError("Cached inference is from a different projection")
                t = np.zeros(y.size, np.float32)
                t[r["idx"]] = r["values"]
                if not np.allclose(y.ravel(), t):
                    raise ValueError("Cached labels are from another view")
        return analyse(
            m["labels"], m["enabled"], x, y, f["student"], f["student_support"], ok
        )


def input_identity(a, sid, run):
    if a.native:
        source = find_native(a.native, sid)
        files = [
            source / "ct.nii.gz",
            *sorted((source / "segmentations").glob("*.nii.gz")),
        ]
        return source, digest(
            [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in files]
        )
    return None, read(run / "dataset" / "volumes" / (sid + ".json"))["sha256"]


@torch.no_grad()
def atlas(a):
    run = a.run
    data = run / "dataset"
    report = run / "results" / "contours" / a.tag
    m = read(data / "manifest.json")
    if m["id"] != read(data / "input_id.json")["id"]:
        raise ValueError("Stale manifest")
    spec = read(run / "protocol.json")
    if m["labels"] != spec["names"]:
        raise ValueError("Inconsistent labels in protocol and manifest")
    names = m["labels"]
    rows = choose(m, run, a)
    model = a.mode
    head = None
    parent = None
    if model not in ("cached", "ct"):
        c = open_run(run, a.local, semantic=a.semantic)
        manifest(c)
        net = load_student(c)
        parent = sha(best_path(c, "full"))
        if model in ("refined", "chosen"):
            head, lock = load_head(c, a.tag)
            if model == "chosen":
                model = lock["choice"]
            if model == "student":
                head = None
            else:
                parent = lock["best_sha"]
    teacher = None
    if a.teacher:
        from organsep.contour_teacher import evaluate, load_teacher

        if a.native:
            raise ValueError("Choose the prepared grid for CT teacher overlays")
        c = open_run(run, a.local, semantic=a.semantic)
        teacher = load_teacher(c)
    results = []
    src = [
        Path(__file__),
        *sorted(Path(__file__).parent.glob("organsep/contour*.py")),
        Path(__file__).parent / "organsep/ct_contours.py",
    ]
    if a.guide:
        src.append(Path(__file__).parent / "organsep/organ_guide.py")
    signature = digest({p.name: sha(p) for p in src})
    for sid, i, ang, p in tqdm(rows, desc="CT cases", unit="scan"):
        if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", sid):
            raise ValueError("Invalid scan ID")
        path = data / "views" / sid / f"view{i:03d}.npz"
        if model != "ct":
            if not verified(path, path.with_suffix(".json")):
                raise IOError(
                    f"Restore the rendered projection {path} or select CT only"
                )
            meta = read(path.with_suffix(".json"))
            if meta["subject"] != sid or not np.isclose(meta["angle"], ang):
                raise ValueError("Stale view metadata")
        source, vol = input_identity(a, sid, run)
        if model == "cached" and not p.exists():
            raise FileNotFoundError(f"Missing prediction at {p}. Choose student or ct.")
        recipe = dict(
            dataset=m["id"],
            scan=sid,
            view=i,
            angle=ang,
            model=model,
            volume=vol,
            guide=a.guide,
            guide_labels=a.labels,
            guide_size=a.guide_size,
            labelled_pages=a.labelled_pages,
            teacher_sha=sha(best_path(c, "teacher")) if teacher is not None else None,
            source=signature,
            input=None if model == "ct" else meta["sha256"],
            weights_or_cache=sha(p) if model == "cached" else parent,
            window=a.window,
            slices=a.slices,
            stack=a.stack,
            stride=a.stride,
            limit=a.limit,
            threshold=0.5,
        )
        root = (
            report
            / "atlases"
            / (model + "_" + digest(recipe)[:12])
            / f"{sid}_view{i:03d}"
        )
        root.mkdir(parents=True, exist_ok=True)
        marker = root / "complete.json"
        if marker.exists():
            old = read(marker)
            if all(
                (root / n).is_file() and (root / n).stat().st_size == sz
                for n, sz in old["files"].items()
            ):
                print("Reusing", root)
                results.append(old["result"])
                continue
            for name, sz in old["files"].items():
                file = root / name
                if (
                    file.is_file()
                    and file.stat().st_size != sz
                    and file.suffix == ".png"
                    and root.resolve() in file.resolve().parents
                ):
                    file.unlink()
        ct = native(source, names) if source else processed(run, sid, names)
        overview(root, sid, ct, a.window, a.slices)
        if teacher is not None:
            evaluate(ct, teacher, c, m["enabled"], root, sid, a.window, a.slices)
        view = None
        if model != "ct":
            if model == "cached":
                view = cached(p, m, path)
            else:
                b = batch([getview(c, (sid, i, ang))], c.device)
                out = net(b["x"])
                if head is not None:
                    out = head(b["x"], out)
                view = evaluate_arrays(c, b, out, m["enabled"])
                del b, out
            description = {
                "cached": "Saved student",
                "student": "Frozen student",
                "refined": "Experimental contour head",
            }[model]
            projection(root, f"{sid}  •  {ang:g}°", ct, view, description, 0.5)
            families(root, ct, view)
            if view["rows"]:
                csvout(root / "metrics.csv", view["rows"])
            atomic_json(root / "summary.json", view["summary"])
        if a.guide:
            from organsep.organ_guide import make_guide

            requested = [n.strip() for n in a.labels.split(",") if n.strip()]
            make_guide(
                root,
                ct,
                view,
                model,
                a.window,
                sid,
                ang,
                requested,
                a.guide_size,
                original=p.parent if model == "cached" else None,
                export_groups=a.labelled_pages,
            )
        paths = pages(root, ct, view, a.window, limit=a.limit)
        coverage = []
        for j, r in enumerate(ct.rows(m["enabled"])):
            coverage.append(
                dict(
                    **r,
                    color=color(j),
                    scored=bool(view["valid"][j]) if view else None,
                    plate=paths.get(j, ""),
                )
            )
        csvout(root / "structures.csv", coverage)
        if a.stack != "none":
            for d in (
                range(3)
                if a.stack == "all"
                else [("axial", "coronal", "sagittal").index(a.stack)]
            ):
                stack(root, ct, d, a.window, a.stride)
        result = dict(
            folder=str(root),
            scan=sid,
            view=i,
            angle=ang,
            model=model,
            grid=ct.mode,
            shape=list(ct.hu.shape),
            visible=len(ct.masks),
            pages=len(set(paths.values())),
            metrics=view["summary"] if view else {},
        )
        files = {
            str(path.relative_to(root)): path.stat().st_size
            for path in root.rglob("*")
            if path.is_file() and path.name != "complete.json" and path.suffix != ".tmp"
        }
        atomic_json(marker, dict(files=files, result=result, settings=recipe))
        results.append(result)
        print("Saved", root)
        del ct, view
    atomic_json(report / "last_atlas.json", results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["atlas", "train", "benchmark"])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--local", type=Path, default=Path("./contour_cache"))
    parser.add_argument("--semantic", type=Path)
    parser.add_argument("--tag", default="edges01")
    parser.add_argument(
        "--mode",
        choices=["cached", "ct", "student", "chosen", "refined"],
        default="cached",
    )
    parser.add_argument(
        "--scope",
        choices=["saved", "one", "all", "train", "val", "test", "unseen"],
        default="saved",
    )
    parser.add_argument("--case", default="s0425")
    parser.add_argument("--view", type=int, default=0)
    parser.add_argument(
        "--native", type=Path, help="Optional extracted NIfTI dataset directory"
    )
    parser.add_argument(
        "--window", type=float, nargs=2, default=[60, 1050], metavar=("CENTER", "WIDTH")
    )
    parser.add_argument("--slices", type=int, nargs=3, metavar=("Z", "Y", "X"))
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="0 exports every present or evaluable structure",
    )
    parser.add_argument(
        "--stack",
        choices=["none", "all", "axial", "coronal", "sagittal"],
        default="none",
    )
    parser.add_argument(
        "--teacher",
        action="store_true",
        help="Overlay the frozen 3D teacher directly on prepared CT slices",
    )
    parser.add_argument(
        "--guide",
        action="store_true",
        help="Export labelled CT and DRR views plus an offline explorer",
    )
    parser.add_argument(
        "--labels",
        default="",
        help="Comma-separated display labels in manifest spelling",
    )
    parser.add_argument("--guide-size", type=int, choices=[1, 2, 3, 4], default=3)
    parser.add_argument("--labelled-pages", action="store_true")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--archive", action="store_true")
    a = parser.parse_args()
    a.run = a.run.resolve()
    if not re.fullmatch("[A-Za-z0-9_-]+", a.tag):
        parser.error("Unsafe experiment tag")
    if a.stride < 1 or a.limit < 0 or a.window[1] <= 0 or a.view < 0:
        parser.error("Check numeric options")
    if not (a.run / "dataset" / "manifest.json").is_file():
        parser.error("No prepared dataset in this run. Run the training setup first.")
    if a.command == "atlas":
        return atlas(a)
    c = open_run(a.run, a.local, a.archive, a.semantic)
    if a.command == "train":
        return train(c, a.tag, a.epochs, a.lr)
    return benchmark(c, a.tag)


if __name__ == "__main__":
    main()
