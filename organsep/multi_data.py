"""Strict inventory, per-mask coverage, patient splits and compact CT/DRR caches."""

import csv
import os
import random
import re
import shutil
import tempfile
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

import nibabel as nib
import numpy as np
import torch
from nibabel.processing import resample_from_to, resample_to_output
from tqdm.auto import tqdm

from .checkpoint import atomic_json
from .data import save_npz
from .geometry import attenuation, project
from .multi_config import LOBES, csvout, digest, read, sha


def rows(file):
    if not file:
        return []
    with open(file, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def stage_archive(c):
    if c.raw.is_dir():
        return c.raw
    if not c.raw.is_file() or c.raw.suffix.lower() != ".zip":
        raise FileNotFoundError(f"Missing directory or ZIP: {c.raw}")
    st = c.raw.stat()
    dest = c.local / (digest([str(c.raw), st.st_mtime_ns, st.st_size]) + ".zip")
    if (
        dest.is_file()
        and dest.stat().st_size == st.st_size
        and zipfile.is_zipfile(dest)
    ):
        return dest
    if shutil.disk_usage(c.local).free < st.st_size + 2 * 2**30:
        print("Insufficient local room for a ZIP copy. Streaming the original archive.")
        return c.raw
    tmp = dest.with_suffix(".part")
    with (
        c.raw.open("rb") as src,
        tmp.open("wb") as dst,
        tqdm(
            total=st.st_size,
            unit="B",
            unit_scale=True,
            desc="Copy ZIP to local storage",
        ) as bar,
    ):
        for b in iter(lambda: src.read(4 * 2**20), b""):
            dst.write(b)
            bar.update(len(b))
    if tmp.stat().st_size != st.st_size or not zipfile.is_zipfile(tmp):
        raise IOError("Incomplete Drive ZIP")
    os.replace(tmp, dest)
    return dest


def inventory(c, source):
    found = {}
    if source.is_file():
        with zipfile.ZipFile(source) as z:
            info = {e.filename: e for e in z.infolist() if not e.is_dir()}
        folders = sorted(
            PurePosixPath(p).parent
            for p in info
            if PurePosixPath(p).name == "ct.nii.gz" and "__MACOSX" not in p
        )

        def signature(path):
            v = info.get(str(path))
            return [v.file_size, v.CRC] if v and v.file_size else None
    else:

        def fail(e):
            raise e

        folders = []
        for parent, dirs, files in os.walk(source, onerror=fail):
            dirs[:] = sorted(x for x in dirs if x not in ("segmentations", "__MACOSX"))
            if "ct.nii.gz" in files:
                folders.append(Path(parent))

        def signature(path):
            try:
                s = path.stat()
            except FileNotFoundError:
                return None
            return [s.st_size, s.st_mtime_ns] if s.st_size else None

    missing = Counter()
    for folder in tqdm(folders, desc="Check CT and mask files", unit="scan"):
        sid = folder.name
        if sid in found or not re.fullmatch("[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", sid):
            raise ValueError(f"Duplicate or invalid scan ID {sid!r}")
        files = {
            "ct": folder / "ct.nii.gz",
            **{
                n: folder / "segmentations" / (n + ".nii.gz")
                for source in c.names[:-1]
                for n in (LOBES if source == "lungs" else [source])
            },
        }
        stamps = {name: signature(p) for name, p in files.items()}
        absent = [n for n in stamps if not stamps[n]]
        missing.update(absent)
        found[sid] = {
            "paths": {n: p for n, p in files.items() if stamps[n]},
            "stamp": digest(stamps),
            "missing": absent,
        }
    audit = {
        "found": len(found),
        "expected": c.expected,
        "missing_by_label": dict(missing),
        "missing_by_scan": {s: v["missing"] for s, v in found.items() if v["missing"]},
    }
    atomic_json(c.report / "inventory.json", audit)
    print(
        f"Found {len(found)} / {c.expected} scans before screening. Missing or zero-length files: {sum(missing.values())}"
    )
    if len(found) != c.expected:
        raise RuntimeError(
            "Incomplete or wrong dataset. Check Drive sync, extraction and expected release. Training stopped."
        )
    if missing["ct"] or (c.strict_masks and missing):
        raise RuntimeError(
            "Inspect results/inventory.json. Restore incomplete data. For intentionally partial labels only, set strict_masks=false."
        )
    return found


def convert(c, paths, absent):
    im = nib.load(str(paths["ct"]))
    if len(im.shape) != 3 or min(im.shape) < 2:
        raise ValueError("Expected a 3-D CT")
    raw = np.asarray(im.dataobj, dtype=np.float32)
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite CT")
    # Keep HU and the class IDs on the same physical grid. Regrid the ID volume
    # once, avoiding 117 dense one-hot volumes and 117 separate downsamplings.
    ids = np.full(im.shape, c.k - 1, dtype=np.uint8)
    status = ["missing"] * (c.k - 1)
    border = [False] * (c.k - 1)
    conflicts = [0] * (c.k - 1)
    native = [0] * (c.k - 1)
    # Specific embedded substructures own overlapping voxels before parent organs.
    priority = {
        "kidney_cyst_left",
        "kidney_cyst_right",
        "atrial_appendage_left",
        "spinal_cord",
        "vertebrae_S1",
    }
    for i in sorted(range(c.k - 1), key=lambda j: c.names[j] not in priority):
        name = c.names[i]
        members = LOBES if name == "lungs" else [name]
        if any(n not in paths for n in members):
            if name in absent:
                status[i] = "verified_absent"
            continue
        mask = np.zeros(im.shape, bool)
        for n in members:
            m = nib.load(str(paths[n]))
            if len(m.shape) != 3:
                raise ValueError(f"Bad mask dimensionality {n}")
            if m.shape != im.shape or not np.allclose(
                m.affine, im.affine, rtol=1e-5, atol=1e-3
            ):
                m = resample_from_to(m, (im.shape, im.affine), order=0, cval=0)
            a = np.asarray(m.dataobj)
            if not np.isfinite(a).all():
                raise ValueError(f"Nonfinite mask {n}")
            mask |= a > 0
        native[i] = int(mask.sum())
        if not native[i]:
            status[i] = "verified_absent" if name in absent else "empty"
            continue
        if name in absent:
            raise ValueError(f"Verified absence conflicts with mask {name}")
        border[i] = any(mask.take([0, -1], axis=d).any() for d in range(3))
        overlap = mask & (ids != c.k - 1)
        conflicts[i] = int(overlap.sum())
        ids[mask & ~overlap] = i
        status[i] = "border" if border[i] else "visible"
    step = max(
        np.linalg.norm(im.affine[:3, :3] * np.array(im.shape), ord=np.inf)
        / (c.max_axis - 2),
        min(im.header.get_zooms()[:3]),
    )
    ct = resample_to_output(
        nib.Nifti1Image(raw, im.affine), voxel_sizes=[step] * 3, order=1, cval=-1000
    )
    label = resample_from_to(
        nib.Nifti1Image(ids, im.affine), (ct.shape, ct.affine), order=0, cval=c.k - 1
    )
    hu = np.asarray(ct.dataobj, dtype=np.float32).clip(-1000, 4000)
    ids = np.asarray(label.dataobj, dtype=np.uint8)
    counts = np.bincount(ids.ravel(), minlength=c.k)
    for i in range(c.k - 1):
        if native[i] and not counts[i]:
            status[i] = "lost_on_grid"
    # Empty files are ambiguous with respect to scan coverage. They carry no
    # named loss. Residual is only a separate target for complete inventories.
    ok = np.array(
        [s in ("visible", "border", "verified_absent") for s in status]
        + [not any(s in ("missing", "lost_on_grid") for s in status)]
    )
    if c.restrict_border:
        ok[:-1] &= ~np.asarray(border)
    report = dict(
        status=status,
        original_voxels=native,
        overlap_removed=conflicts,
        voxels=counts.tolist(),
        valid=ok.tolist(),
        spacing_mm=float(step),
        shape=list(hu.shape),
        affine=ct.affine.tolist(),
    )
    return dict(
        hu=hu.transpose(2, 1, 0),
        labels=ids.transpose(2, 1, 0),
        spacing=np.array([step] * 3),
        valid=ok,
    ), report


def verified(path, marker):
    if not path.exists() or not marker.exists():
        return False
    try:
        meta = read(marker)
        return path.stat().st_size == meta["bytes"] and sha(path) == meta["sha256"]
    except (ValueError, KeyError, OSError):
        return False


def commit_npz(path, meta, **kw):
    save_npz(path, **kw)
    atomic_json(
        path.with_suffix(".json"),
        {**meta, "bytes": path.stat().st_size, "sha256": sha(path)},
    )


def split_cases(c, accepted, patients):
    groups = {s: patients.get(s, s) for s in accepted}
    unique = sorted(set(groups.values()))
    if len(unique) < 5:
        raise RuntimeError("Too few eligible independent groups. Inspect coverage.csv.")
    random.Random(c.split_seed).shuffle(unique)
    n = max(1, round(0.15 * len(unique)))
    by = {
        p: ("test" if j < n else "val" if j < 2 * n else "train")
        for j, p in enumerate(unique)
    }
    return {
        s: dict(group=digest(["group", g])[:16], split=by[g]) for s, g in groups.items()
    }


def prepare(c):
    source = stage_archive(c)
    files = inventory(c, source)
    patients = {}
    for r in rows(c.patient_map):
        s, p = r["subject"].strip(), r["patient"].strip()
        if not p or s in patients:
            raise ValueError(
                "Patient IDs must be nonempty and each subject listed once"
            )
        patients[s] = p
    if c.patient_map and set(files) - set(patients):
        raise ValueError("Patient map must cover every scan")
    absent = {s: set() for s in files}
    for r in rows(c.absent_csv):
        if r["label"] not in c.names[:-1]:
            raise ValueError("Unknown absence label")
        absent[r["subject"]].add(r["label"])
    stamp = digest(
        [
            c.spec,
            {s: v["stamp"] for s, v in files.items()},
            patients,
            {s: sorted(a) for s, a in absent.items()},
        ]
    )
    mark = c.data / "input_id.json"
    if mark.exists() and read(mark)["id"] != stamp:
        raise RuntimeError(
            "Input inventory or patient mapping changed. Choose a new run directory."
        )
    atomic_json(mark, {"id": stamp})
    accepted = {}
    reports = {}
    z = zipfile.ZipFile(source) if source.is_file() else None
    try:
        for sid in tqdm(sorted(files), desc="Prepare CT volumes", unit="scan"):
            path = c.data / "volumes" / (sid + ".npz")
            if not verified(path, path.with_suffix(".json")):
                paths = files[sid]["paths"]
                with tempfile.TemporaryDirectory(dir=c.local) as d:
                    if z is not None:
                        local = {}
                        for n, p in paths.items():
                            dest = Path(d) / (n + ".nii.gz")
                            with z.open(str(p)) as fi, dest.open("wb") as fo:
                                shutil.copyfileobj(fi, fo)
                            local[n] = dest
                        paths = local
                    try:
                        arr, meta = convert(c, paths, absent[sid])
                    except Exception as e:
                        raise RuntimeError(
                            f"Failed CT {sid}. Fix the source before continuing. {e}"
                        ) from e
                    invalidate(c, path)
                    commit_npz(path, meta, **arr)
            rep = reports[sid] = read(path.with_suffix(".json"))
            if any(np.array(rep["voxels"][:-1]) * np.array(rep["valid"][:-1])):
                accepted[sid] = rep
    finally:
        if z:
            z.close()
    split = split_cases(c, accepted, patients)
    dev = sorted({r["group"] for r in split.values() if r["split"] == "val"})
    held = (
        set(dev[: max(1, len(dev) // 3)])
        if c.reserve_calibration and len(dev) > 1
        else set()
    )
    for r in split.values():
        r["calibration"] = r["group"] in held
    cov = []
    for s, r in reports.items():
        for i, name in enumerate(c.names[:-1]):
            cov.append(
                dict(
                    subject=s,
                    split=split.get(s, {}).get("split", "excluded"),
                    label=name,
                    status=r["status"][i],
                    native_voxels=r["original_voxels"][i],
                    removed_overlap=r["overlap_removed"][i],
                    grid_voxels=r["voxels"][i],
                )
            )
    csvout(c.report / "coverage.csv", cov)
    for split_name in ("train", "val", "test"):
        if not any(x["split"] == split_name for x in split.values()):
            raise RuntimeError("Empty split")
    counts = {
        k: np.sum(
            [
                (np.asarray(accepted[s]["voxels"]) > 0) & np.array(accepted[s]["valid"])
                for s in split
                if split[s]["split"] == k
            ],
            axis=0,
        ).tolist()
        for k in ("train", "val", "test")
    }
    csvout(
        c.report / "label_counts.csv",
        [
            dict(label=n, **{k: v[i] for k, v in counts.items()})
            for i, n in enumerate(c.names)
        ],
    )
    missing = [n for n, count in zip(c.names, counts["train"]) if not count]
    if missing:
        print("No positive train example. These channels are disabled:", missing)
    manifest = dict(
        id=stamp,
        cases=split,
        labels=c.names,
        enabled=[n > 0 for n in counts["train"][:-1]] + [True],
        unit="patient" if c.patient_map else "scan",
        excluded=sorted(set(reports) - set(split)),
    )
    atomic_json(c.data / "manifest.json", manifest)
    print(
        "Split by",
        manifest["unit"],
        Counter(m["split"] for m in split.values()),
        "excluded",
        len(manifest["excluded"]),
    )
    if not c.patient_map:
        print("No verified patient map supplied. Results are grouped by scan only.")


def manifest(c):
    m = read(c.data / "manifest.json")
    if m["labels"] != c.names or m["id"] != read(c.data / "input_id.json")["id"]:
        raise ValueError("Stale data manifest")
    return m


@torch.no_grad()
def sparse_project(mu, labels, spacing, angle, c, attributes=None):
    """Trilinear midpoint integration matched to organsep.geometry.project.
    Accumulate each corner into its label bin without a [K,Z,Y,X] one-hot array.
    """
    if getattr(c, "renderer", "torch") == "diffdrr":
        channels = 1 if attributes is None else attributes.size(0) + 1
        full = mu.new_zeros(c.k, channels, c.size, c.size)
        for k in labels.unique().tolist():
            w = mu * (labels == k)
            src = (
                w[None] if attributes is None else torch.cat((w[None], attributes * w))
            )
            full[k] = project(
                src,
                spacing,
                angle,
                c.size,
                c.samples,
                c.geometry,
                c.chunk,
                backend="diffdrr",
            )
        return full[:, 0] if attributes is None else (full[:, 0], full[:, 1:])
    if attributes is not None:
        attrs = attributes.flatten(1).T.contiguous()
        extra = mu.new_zeros((c.size**2, c.k, attrs.size(1)))
    z, y, x = labels.shape
    size = c.size
    lengths = mu.new_tensor([x, y, z]) * mu.new_tensor(spacing)
    radius = torch.linalg.vector_norm(lengths) * 0.5
    a = np.deg2rad(angle)
    direction = mu.new_tensor([np.sin(a), np.cos(a), 0])
    u = mu.new_tensor([np.cos(a), -np.sin(a), 0])
    v = mu.new_tensor([0.0, 0.0, 1.0])
    axis = (torch.arange(size, device=mu.device) + 0.5) * 2 / size - 1
    yy, xx = torch.meshgrid(-axis, axis, indexing="ij")
    off = (xx.flatten()[:, None] * u + yy.flatten()[:, None] * v) * (1.03 * radius)
    if c.geometry == "cone":
        origin = (-4 * radius * direction).expand_as(off)
        ray = torch.nn.functional.normalize(
            4 * radius * direction + 2 * off - origin, dim=-1
        )
    else:
        origin = off - 2 * radius * direction
        ray = direction.expand_as(origin)
    t = (torch.arange(c.samples, device=mu.device) + 0.5) / c.samples
    out = mu.new_zeros((size**2, c.k))
    strides = (1, x, x * y)
    high = mu.new_tensor([x - 1, y - 1, z - 1])
    mu, lab = mu.flatten(), labels.flatten().long()
    for j in range(0, len(origin), c.chunk):
        o, r = origin[j : j + c.chunk], ray[j : j + c.chunk]
        flat = r.abs() < 1e-8
        safe = torch.where(flat, 1.0, r)
        aa, bb = (-lengths / 2 - o) / safe, (lengths / 2 - o) / safe
        lo = torch.where(flat, -torch.inf, torch.minimum(aa, bb)).amax(-1).clamp_min(0)
        hi = torch.where(flat, torch.inf, torch.maximum(aa, bb)).amin(-1)
        d = (
            (hi - lo)
            .clamp_min(0)
            .masked_fill((flat & (o.abs() > lengths / 2)).any(-1), 0)
        )
        pos = o[:, None] + r[:, None] * (lo[:, None] + d[:, None] * t)[..., None]
        xyz = torch.minimum(
            ((pos / lengths + 0.5) * (high + 1) - 0.5).clamp_min(0), high
        )
        base = xyz.floor()
        f = xyz - base
        ib = base.long()
        # Choose a valid neighbor even at the upper border.
        corners = [
            [
                (ib[..., l] * strides[l], 1 - f[..., l]),
                ((ib[..., l] + 1).clamp_max((x, y, z)[l] - 1) * strides[l], f[..., l]),
            ]
            for l in range(3)
        ]
        acc = out[j : j + len(o)]
        for ix, wx in corners[0]:
            for iy, wy in corners[1]:
                for iz, wz in corners[2]:
                    p = ix + iy + iz
                    wgt = mu[p] * (wx * wy * wz)
                    acc.scatter_add_(1, lab[p], wgt)
                    if attributes is not None:
                        extra[j : j + len(o)].scatter_add_(
                            1,
                            lab[p][..., None].expand(-1, -1, attrs.size(1)),
                            attrs[p] * wgt[..., None],
                        )
        if attributes is not None:
            extra[j : j + len(o)].mul_(d[:, None, None] / c.samples)
        acc.mul_(d[:, None] / c.samples)
    layers = out.T.reshape(c.k, size, size).contiguous()
    if attributes is None:
        return layers
    return layers, extra.permute(1, 2, 0).reshape(c.k, -1, size, size)


def records(c, split):
    ds = manifest(c)["cases"]
    key = "test" if split == "unseen" else ("val" if split == "calibration" else split)
    is_cal = split == "calibration" and any(r.get("calibration") for r in ds.values())
    angles = c.unseen if split == "unseen" else c.angles
    start = len(c.angles) if split == "unseen" else 0
    return [
        (s, i, a)
        for s, r in ds.items()
        if r["split"] == key and r.get("calibration", False) == is_cal
        for i, a in enumerate(angles, start)
    ]


def viewpath(c, s, i):
    return c.data / "views" / s / f"view{i:03d}.npz"


def localfile(c, path):
    """Read-through disk cache bounded by a free-space floor and a session budget."""
    if c.cache_gb <= 0:
        return path
    root = c.local / digest([str(c.run), c.version])[:16]
    dst = root / path.relative_to(c.run)
    if dst.is_file():
        return dst
    if not hasattr(c, "_used"):
        c._used = (
            sum(p.stat().st_size for p in root.rglob("*.npz")) if root.exists() else 0
        )
    size = path.stat().st_size
    if (
        c._used + size > c.cache_gb * 2**30
        or shutil.disk_usage(c.local).free < size + 2 * 2**30
    ):
        return path
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    shutil.copyfile(path, tmp)
    if tmp.stat().st_size != size:
        raise IOError(f"Truncated copy {path}")
    os.replace(tmp, dst)
    c._used += size
    return dst


def invalidate(c, path):
    """A rebuilt durable file must never be shadowed by a stale runtime copy."""
    local = c.local / digest([str(c.run), c.version])[:16] / path.relative_to(c.run)
    if local.is_file():
        local.unlink()


def volume(c, s):
    with np.load(
        localfile(c, c.data / "volumes" / (s + ".npz")), allow_pickle=False
    ) as f:
        return {k: f[k] for k in f.files}


@torch.no_grad()
def render(c):
    m = manifest(c)
    total = sum(len(records(c, split)) for split in ("train", "val", "test", "unseen"))
    if any(r.get("calibration") for r in m["cases"].values()):
        total += len(records(c, "calibration"))
    with tqdm(total=total, desc="DRR views", unit="view") as bar:
        for s, item in m["cases"].items():
            angles = c.angles + (c.unseen if item["split"] == "test" else [])
            v = None
            for i, a in enumerate(angles):
                p = viewpath(c, s, i)
                if not verified(p, p.with_suffix(".json")):
                    if v is None:
                        v = volume(c, s)
                        mu = attenuation(torch.tensor(v["hu"], device=c.device))
                        lab = torch.tensor(v["labels"], device=c.device)
                    y = sparse_project(mu, lab, v["spacing"], a, c)
                    mix = project(
                        mu[None],
                        v["spacing"],
                        angle=a,
                        size=c.size,
                        samples=c.samples,
                        geometry=c.geometry,
                        chunk=c.chunk,
                        backend=c.renderer,
                    )
                    error = (y.sum(0) - mix[0]).abs().max().item()
                    if (
                        not np.isfinite(error)
                        or error > 0.001 + float(mix.max()) * 1e-4
                    ):
                        raise RuntimeError(
                            f"Ray conservation failed for {s} {a}: {error}"
                        )
                    flat = y.flatten()
                    idx = flat.nonzero().flatten()
                    valid = v["valid"].copy()
                    # Skip vanishing small targets in this view and labels unseen at training.
                    lost = (np.bincount(v["labels"].ravel(), minlength=c.k) > 0) & (
                        y.amax((1, 2)).cpu().numpy() <= 1e-5
                    )
                    valid &= ~lost
                    valid &= np.asarray(m["enabled"])
                    if (
                        ~np.asarray(m["enabled"])
                        & (np.bincount(v["labels"].ravel(), minlength=c.k) > 0)
                    ).any():
                        valid[-1] = False
                    invalidate(c, p)
                    commit_npz(
                        p,
                        dict(subject=s, angle=a, max_error=error),
                        idx=idx.cpu().numpy().astype(np.int32),
                        values=flat[idx].cpu().numpy(),
                        valid=valid,
                        angle=np.float32(a),
                        mixed=mix.cpu().numpy(),
                    )
                bar.update()
    atomic_json(c.data / "rendered.json", {"id": m["id"], "views": total})


def getview(c, rec):
    s, i, a = rec
    p = localfile(c, viewpath(c, s, i))
    y = np.zeros(c.k * c.size * c.size, np.float32)
    with np.load(p, allow_pickle=False) as f:
        if not np.isclose(float(f["angle"]), a):
            raise RuntimeError("Stale angle")
        y[f["idx"]] = f["values"]
        return {
            "y": torch.from_numpy(y.reshape(c.k, c.size, c.size)),
            "x": torch.from_numpy(f["mixed"]),
            "valid": torch.from_numpy(f["valid"]),
            "angle": torch.tensor(float(a)),
        }
