"""Optional validation study of one global support threshold for the original student."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm.auto import tqdm

from .checkpoint import atomic_json
from .contour_refiner import check_groups, grouped
from .multi_config import csvout, digest, read, sha
from .multi_data import getview, manifest, records
from .multi_train import batch, best_path, load_student
from .organ_guide import focus_names, overview, savefig

GRID = (
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.925,
    0.95,
    0.975,
    0.99,
    0.995,
)
FIELDS = [
    "dice",
    "precision",
    "recall",
    "iou",
    "count_mae",
    "predicted_mean_count",
    "reference_mean_count",
]


def score(b, prob, enabled, t):
    valid = b["valid"][0, :-1].bool() & enabled[:-1]
    g = b["y"][0, :-1][valid] > 1e-4
    pred = prob[0, :-1][valid] >= t

    def area(v):
        return v.sum((-2, -1)).float()

    gn, pn, inter = area(g), area(pred), area(g & pred)
    pos = gn > 0
    if not pos.any():
        return None

    def macro(v):
        return float(v[pos].mean())

    pc = pred.sum(0).float()
    gc = g.sum(0).float()
    return dict(
        dice=macro(2 * inter / (gn + pn).clamp_min(1)),
        precision=macro(inter / pn.clamp_min(1)),
        recall=macro(inter / gn.clamp_min(1)),
        iou=macro(inter / (gn + pn - inter).clamp_min(1)),
        count_mae=float((pc - gc).abs().mean()),
        predicted_mean_count=float(pc.mean()),
        reference_mean_count=float(gc.mean()),
    )


def choose(rows):
    if not rows or any(r["split"] != "val" for r in rows):
        raise ValueError("Threshold fitting accepts validation rows only")
    base = next(r for r in rows if r["threshold"] == 0.5)
    possible = [
        r
        for r in rows
        if r["recall"] >= 0.9 * base["recall"]
        and r["count_mae"] <= base["count_mae"]
        and r["precision"] >= base["precision"]
        and r["dice"] > base["dice"]
    ]
    return (
        max(possible, key=lambda r: (r["dice"], -abs(r["threshold"] - 0.5)))
        if possible
        else base
    )


@torch.inference_mode()
def study(c, root):
    m = manifest(c)
    check_groups(m)
    net = load_student(c)
    enabled = torch.tensor(m["enabled"], device=c.device, dtype=torch.bool)
    identity = digest([m["id"], sha(best_path(c, "full")), sha(__file__)])
    dst = root / "thresholds" / identity[:12]
    dst.mkdir(parents=True, exist_ok=True)

    def collect(split, grid):
        rows = []
        for rec in tqdm(records(c, split), desc="Support • " + split, unit="view"):
            sid, i, angle = rec
            # Cache one row block after each completed view. No logits are saved.
            cache = dst / "views" / split / f"{sid}_{i:03d}.json"
            if cache.exists():
                previous = read(cache)
                if previous["grid"] == list(grid):
                    rows.extend(previous["rows"])
                    continue
            b = batch([getview(c, rec)], c.device)
            prob = net(b["x"])["support"].sigmoid()
            block = []
            for t in grid:
                val = score(b, prob, enabled, t)
                if val is not None:
                    block.append(
                        dict(
                            split=split,
                            scan=sid,
                            group=m["cases"][sid]["group"],
                            angle=angle,
                            threshold=t,
                            **val,
                        )
                    )
            atomic_json(cache, dict(grid=list(grid), rows=block))
            rows.extend(block)
        if not rows:
            raise ValueError(f"No scorable {split} examples")
        csvout(dst / (split + "_views.csv"), rows)
        agg = []
        for t in grid:
            groups, summary = grouped([r for r in rows if r["threshold"] == t], FIELDS)
            agg.append(dict(split=split, groups=len(groups), threshold=t, **summary))
        return agg

    val = collect("val", GRID)
    winner = choose(val)
    csvout(dst / "validation_sweep.csv", val)
    t = winner["threshold"]
    decision = dict(
        identity=identity,
        threshold=t,
        validation_groups=winner["groups"],
        baseline=0.5,
        policy="Highest positive-label mean Dice with preserved precision, at least 90% of baseline recall and no higher count MAE. Ties stay at 0.50.",
    )
    # Write the locked rule before any test access. No training or inference file is changed.
    atomic_json(dst / "validation_lock.json", decision)
    grid = sorted({0.5, t})
    summary = [r for r in val if r["threshold"] in grid]
    for split in ["test", "unseen"]:
        summary += collect(split, grid)
    csvout(dst / "comparison.csv", summary)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2), layout="constrained")
    for ax, fields in zip(axes, [["dice", "precision", "recall"], ["count_mae"]]):
        for k, col in zip(fields, ["#0F7772", "#DB7243", "#364B80"]):
            ax.plot(
                GRID, [r[k] for r in val], "o-", color=col, label=k.replace("_", " ")
            )
        ax.axvline(0.5, color="#667788", ls="--", label="Original 0.50")
        ax.axvline(t, color="#A1385A", ls=":", lw=2, label=f"Locked {t:g}")
        ax.set_xlabel("Support threshold")
        ax.grid(alpha=0.16)
        ax.legend(fontsize=8)
    axes[0].set_title("Validation   /   Positive structures")
    axes[1].set_title("Validation   /   Structures per ray")
    savefig(fig, dst / "validation.png")
    # A separately named visualization, never passed into the original evaluation.
    last = c.report / "last_inference.json"
    if last.is_file():
        meta = read(last)
        path = c.report / "inference" / Path(meta["path"]).name / "inference.npz"
        if (
            path.is_file()
            and meta["student_sha"] == sha(best_path(c, "full"))
            and not meta.get("prompt")
        ):
            with np.load(path, allow_pickle=False) as f:
                if "target" in f and f["labels"].tolist() == c.names:
                    names = focus_names(c.names, f["valid"] & f["enabled"], [], 3)
                    idx = [c.names.index(n) for n in names]
                    if names:
                        x = np.log1p(f["mixed"][0])
                        x /= max(x.max(), 1e-8)
                        overview(
                            dst / "locked_example.png",
                            x,
                            f["target"][idx] > 1e-4,
                            f["student_support"][idx] >= t,
                            names,
                            f"{meta['source'][0]}   /   Support at {t:g}",
                            "Exploratory validation threshold. Original branch images and evaluation remain unchanged.",
                            t,
                        )
    atomic_json(root / "last_thresholds.json", dict(**decision, folder=str(dst)))
    print("Threshold study", dst)
