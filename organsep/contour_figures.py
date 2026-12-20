"""CT reference atlases, multi-label DRR contours and overlap diagnostics."""

import colorsys
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from tqdm.auto import tqdm

from .contour_metrics import pair_table
from .multi_config import csvout

INK = "#102C40"
TEAL = "#116D70"
REF = "#43F2C8"
PRED = "#FEC05A"
ORG = ("Axial", "Coronal", "Sagittal")
ORIENT = (("L", "R", "A"), ("L", "R", "S"), ("P", "A", "S"))
PRIORITY = [
    "heart",
    "lung_upper_lobe_left",
    "lung_upper_lobe_right",
    "lungs",
    "liver",
    "kidney_left",
    "kidney_right",
    "spleen",
    "aorta",
    "stomach",
    "small_bowel",
    "brain",
]


def color(j):
    return to_hex(
        colorsys.hsv_to_rgb(
            (j * 0.61803398875 + 0.03) % 1, 0.6 + 0.31 * ((j % 4) / 3), 1.0
        )
    )


def label(n):
    return n.replace("_", " ")


def panel(n, m, title, note, w=3.3, h=3.0, left=0.4, bottom=0.52):
    width = w * m + left + 0.35
    height = h * n + 1.08 + bottom
    fig, axs = plt.subplots(
        n, m, squeeze=False, figsize=(width, height), facecolor="#F5F8FA"
    )
    fig.subplots_adjust(
        left=left / width,
        right=1 - 0.32 / width,
        top=1 - 1.05 / height,
        bottom=bottom / height,
        wspace=0.055,
        hspace=0.14,
    )
    fig.text(0.35 / width, 1 - 0.34 / height, title, size=15, weight="bold", color=INK)
    fig.text(0.35 / width, 1 - 0.61 / height, note, size=9.5, color="#445B6B")
    for ax in axs.flat:
        ax.set(xticks=[], yticks=[], facecolor="#0A1A25")
        for s in ax.spines.values():
            s.set_visible(False)
    return fig, axs


def save(fig, path, dpi=150):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    try:
        fig.savefig(temp, dpi=dpi, format="png")
        os.replace(temp, path)
    finally:
        plt.close(fig)


def text(ax, s, x=0.03, y=0.96, **kw):
    ax.text(
        x,
        y,
        s,
        transform=ax.transAxes,
        size=kw.pop("size", 8),
        color=kw.pop("color", "white"),
        ha=kw.pop("ha", "left"),
        va=kw.pop("va", "top"),
        bbox=dict(fc="#071721", alpha=0.80, ec="none", pad=2),
        **kw,
    )


def trace(ax, mask, c, dash=False, lw=1.05):
    if mask.any():
        # Padding preserves contours touching the edge of the detector.
        h, w = mask.shape
        for edge, width in [("#061520", lw + 1.1), (c, lw)]:
            ax.contour(
                np.arange(-1, w + 1),
                np.arange(-1, h + 1),
                np.pad(mask, 1),
                [0.5],
                colors=[edge],
                linewidths=width,
                linestyles="--" if dash else "-",
            )
        ax.set(xlim=(-0.5, w - 0.5), ylim=(h - 0.5, -0.5))


def plane(ax, ct, d, i, window, j=None):
    frame, masks = ct.plane(d, i, j)
    center, width = window
    a, b = np.delete(ct.spacing, d)
    ax.imshow(
        frame[::-1],
        vmin=center - width / 2,
        vmax=center + width / 2,
        cmap="gray",
        aspect=a / b,
        interpolation="nearest",
    )
    shared = np.zeros(frame.shape, np.uint8)
    for k, mask in masks.items():
        trace(
            ax,
            mask[::-1],
            color(k) if j is None else REF,
            lw=0.95 if j is None else 1.3,
        )
        shared += mask
    if j is not None and hasattr(ct, "prediction") and j in ct.dice3d:
        trace(ax, ct.prediction.take(i, axis=d)[::-1] == j, PRED, dash=True, lw=1.2)
    if (shared > 1).any():
        ax.imshow(
            np.ma.masked_where(shared[::-1] < 2, shared[::-1]),
            cmap="autumn",
            vmin=1,
            vmax=4,
            alpha=0.84,
            aspect=a / b,
            interpolation="nearest",
        )
    l, r, t = ORIENT[d]
    text(ax, l, y=0.5, va="center")
    text(ax, r, x=0.97, y=0.5, va="center", ha="right")
    text(ax, t, x=0.5, ha="center")
    text(ax, f"{ORG[d]}  {i}", y=0.035, va="bottom")
    return set(masks)


def overview(root, sid, ct, window, indices=None):
    ids = indices or [ct.best(d) for d in range(3)]
    if len(ids) != 3 or any(i < 0 or i >= n for i, n in zip(ids, ct.hu.shape)):
        raise ValueError(f"Choose Z, Y, X indices inside {ct.hu.shape}")
    union = sorted(set().union(*(ct.plane(d, i)[1] for d, i in enumerate(ids))))
    foot = 1.0 + 0.22 * ((len(union) + 3) // 4)
    fig, axs = panel(
        1,
        3,
        f"{sid}    /    {ct.mode}   •   reference contours",
        f"Window center {window[0]:g} HU   /   width {window[1]:g} HU    •    {len(union)} structures visible across these planes    •    Zero-based slice indices",
        w=4.9,
        h=4.9,
        bottom=foot,
    )
    for d, i in enumerate(ids):
        plane(axs[0, d], ct, d, i, window)
    handles = [
        Line2D([], [], color=color(j), lw=3, label=label(ct.names[j])) for j in union
    ]
    if handles:
        fig.legend(
            handles=handles,
            loc="lower left",
            bbox_to_anchor=(
                0.02,
                0.46 / fig.get_figheight(),
                0.96,
                (foot - 0.60) / fig.get_figheight(),
            ),
            mode="expand",
            fontsize=8,
            ncol=4,
            frameon=True,
            facecolor="#122C3E",
            edgecolor="none",
            framealpha=1,
            labelcolor="white",
        )
    footer = (
        "Warm fill marks voxels shared by two or more original masks."
        if ct.mode == "Native CT"
        else "Prepared labels assign a single structure per voxel. Choose native CT to inspect original mask intersections."
    )
    fig.text(0.025, 0.22 / fig.get_figheight(), footer, color=INK, fontsize=9)
    save(fig, root / "01_ct_reference.png")


def drr(ax, x):
    im = np.log1p(np.maximum(x, 0))
    ax.imshow(
        im,
        cmap="gray",
        interpolation="nearest",
        vmin=0,
        vmax=max(0.001, float(im.max())),
    )


def projection(root, case, ct, a, model, threshold):
    ids = np.flatnonzero(a["valid"])
    fig, axs = panel(
        2,
        3,
        f"{case}    /    Shared projection rays",
        f"{model}    •    Reference > 0.0001    /    support probability ≥ {threshold:.2f}    •    {len(ids)} scorable structures    •    Residual excluded",
        w=4.2,
        h=3.83,
        bottom=0.72,
    )
    titles = [
        "Mixed projection",
        "Reference contours",
        "Predicted contours",
        "Reference count",
        "Predicted count",
        "Overlap region   /   2+ structures",
    ]
    for ax, title in zip(axs.flat, titles):
        drr(ax, a["x"])
        ax.set_title(title, color=TEAL, size=11, weight="bold")
    for j in ids:
        for col, key in enumerate(["gt", "pred"], 1):
            trace(axs[0, col], a[key][j], color(j), lw=0.8)
    mx = max(2, float(max(a["true_count"].max(), a["pred_count"].max())))
    for idx, key in enumerate(["true_count", "pred_count"]):
        m = a[key]
        im = axs[1, idx].imshow(
            np.ma.masked_equal(m, 0),
            cmap="magma",
            interpolation="nearest",
            alpha=0.91,
            vmin=0,
            vmax=mx,
        )
    cb = fig.colorbar(
        im, cax=fig.add_axes([0.033, 0.038, 0.29, 0.011]), orientation="horizontal"
    )
    cb.ax.tick_params(labelsize=8)
    cb.ax.set_title("Structures per ray", size=8, color=INK)
    ref, pred = a["true_count"] >= 2, a["pred_count"] >= 2
    errormap(axs[1, 2], ref, pred)
    fig.text(
        0.385,
        0.032,
        "Cyan = both     •     Red = missed     •     Amber = extra",
        fontsize=10,
        color=INK,
        weight="bold",
    )
    save(fig, root / "02_drr_overlap.png")
    pairs = pair_table(ct.names, a)
    csvout(
        root / "pairs.csv",
        pairs,
        fields=[
            "a",
            "b",
            "ref_pixels",
            "pred_pixels",
            "tp",
            "fp",
            "fn",
            "dice",
            "iou",
            "precision",
            "recall",
        ],
    )
    if pairs:
        p = pairs[:12][::-1]
        f, ax = plt.subplots(figsize=(11, 1.7 + 0.44 * len(p)), layout="constrained")
        y = np.arange(len(p))
        for off, key, col, name in [
            (0.18, "ref_pixels", TEAL, "Reference"),
            (-0.18, "pred_pixels", "#DA7844", "Prediction"),
        ]:
            ax.barh(y + off, [r[key] for r in p], height=0.32, color=col, label=name)
        ax.set_yticks(
            y, [label(r["a"]) + "  +  " + label(r["b"]) for r in p], fontsize=9
        )
        ax.set_title(
            f"{case}    /    Organ pairs with shared rays",
            color=INK,
            weight="bold",
            loc="left",
            pad=25,
        )
        ax.legend(loc="lower right", bbox_to_anchor=(1, 0.998), ncol=2, frameon=False)
        ax.set_xlabel("Number of detector pixels shared by the two structures")
        ax.spines[["top", "right", "left"]].set_visible(False)
        save(f, root / "03_pairs.png")


def errormap(ax, g, p):
    rgba = np.zeros((*g.shape, 4))
    rgba[g & p] = [0.12, 0.85, 0.89, 0.78]
    rgba[g & ~p] = [1, 0.20, 0.28, 0.88]
    rgba[p & ~g] = [1, 0.69, 0.02, 0.85]
    ax.imshow(rgba, interpolation="nearest")


def pages(root, ct, a, window, per=5, limit=0):
    order = [ct.names.index(n) for n in PRIORITY if n in ct.names]
    order += [j for j in range(len(ct.names) - 1) if j not in order]
    ids = [j for j in order if j in ct.masks or (a and a["valid"][j])]
    if limit:
        ids = ids[:limit]
    metrics = {r["label"]: r for r in a["rows"]} if a else {}
    paths = {}
    for start in tqdm(range(0, len(ids), per), desc="Organ plates", unit="page"):
        batch = ids[start : start + per]
        no = 1 + start // per
        p = root / "structures" / f"plate_{no:03d}.png"
        for j in batch:
            paths[j] = str(p.relative_to(root))
        if p.is_file() and p.stat().st_size > 0:
            continue
        heads = ["Axial CT", "Coronal CT", "Sagittal CT"]
        if a:
            heads += ["Projected contours", "Pixel agreement"]
        note = (
            "CT reference at maximum area per plane. DRR contours use solid mint for reference and dashed gold for predicted support."
            if a
            else "Each panel shows the reference on the slice of maximum area for this structure."
        )
        if hasattr(ct, "prediction"):
            note = (
                "Mint = reference. Dashed gold = CT teacher on scorable CT masks and student support on the DRR."
                if a
                else "Solid mint = reference. Dashed gold = CT teacher on scorable structures."
            )
        f, axs = panel(
            len(batch),
            len(heads),
            f"{root.name}    /    {ct.mode} and structures    •    {no:02}",
            note,
            w=2.77 if a else 3.28,
            h=2.68,
            left=2.13,
            bottom=0.6,
        )
        for ax, t in zip(axs[0], heads):
            ax.set_title(t, color=TEAL, size=10, weight="bold")
        for j, row in zip(batch, axs):
            name = ct.names[j]
            import textwrap

            title = textwrap.fill(label(name), 20)
            if hasattr(ct, "prediction"):
                v = ct.dice3d.get(j)
                title += f"\nCT Dice {v:.3f}" if v is not None else "\nCT unscored"
            if name in metrics:
                dice = metrics[name]["dice"]
                title += (
                    f"\nDRR Dice {dice:.3f}" if dice is not None else "\nBoth empty"
                )
            row[0].set_ylabel(
                title,
                rotation=0,
                va="center",
                ha="right",
                size=9,
                color=INK,
                weight="bold",
                labelpad=10,
            )
            for d in range(3):
                if j in ct.masks:
                    plane(row[d], ct, d, ct.peak[j][d], window, j)
                else:
                    text(row[d], "No CT mask", 0.5, 0.5, ha="center")
            if not a:
                continue
            for ax in row[3:]:
                drr(ax, a["x"])
            if not a["valid"][j]:
                for ax in row[3:]:
                    text(ax, "Unscored", 0.5, 0.5, ha="center")
                continue
            g, b = a["gt"][j], a["pred"][j]
            trace(row[3], g, REF, lw=1.4)
            trace(row[3], b, PRED, dash=True, lw=1.3)
            errormap(row[4], g, b)
        foot = (
            "Pixel agreement    •    Cyan = both     /     Red = missed     /     Amber = extra. DRR Dice measures 2D support."
            if a
            else "Each slice number refers to the displayed CT grid."
        )
        f.text(0.023, 0.22 / f.get_figheight(), foot, size=9, color=INK)
        save(f, p)
    return paths


def stack(root, ct, axis, window, stride):
    slices = list(range(0, ct.hu.shape[axis], stride))
    for start in tqdm(range(0, len(slices), 12), desc="CT stack", unit="page"):
        sub = slices[start : start + 12]
        p = root / "stack" / f"{ORG[axis]}_{start // 12 + 1:03}.png"
        if p.is_file():
            continue
        fig, axs = panel(
            3,
            4,
            f"{root.name}    /    {ORG[axis]} slices",
            "CT reference masks    •    All visible structures on each slice    •    See structures.csv for colors",
            w=3.5,
            h=3.45,
        )
        for ax, i in zip(axs.flat, sub):
            plane(ax, ct, axis, i, window)
        for ax in list(axs.flat)[len(sub) :]:
            ax.axis("off")
        save(fig, p)


def families(root, ct, a):
    """Separate pages mean adjacent bones and vessels need not share the same key."""
    from .multi_config import FAMILIES

    parts = {k: list(v) for k, v in FAMILIES.items()}
    parts["respiratory"].append("lungs")
    for family, names in parts.items():
        ids = [
            ct.names.index(n)
            for n in names
            if n in ct.names and a["valid"][ct.names.index(n)]
        ]
        for start in range(0, len(ids), 8):
            subset = ids[start : start + 8]
            p = root / "families" / f"{family}_{1 + start // 8:02d}.png"
            if p.is_file():
                continue
            f, axs = panel(
                1,
                3,
                f"{root.name}    /    {family.title()}   •   group {1 + start // 8}",
                "Each color identifies the same structure across both contour panels. Shared rays count only structures in this group.",
                w=4.7,
                h=4.25,
                bottom=1.45,
            )
            for ax, title in zip(
                axs.flat,
                ["Reference", "Predicted support", "Shared rays within this group"],
            ):
                drr(ax, a["x"])
                ax.set_title(title, color=TEAL, weight="bold", size=10)
            for col, key in enumerate(["gt", "pred"]):
                for j in subset:
                    trace(axs[0, col], a[key][j], color(j), lw=1.25)
            g, b = [a[key][subset].sum(0) >= 2 for key in ("gt", "pred")]
            errormap(axs[0, 2], g, b)
            if not (g | b).any():
                text(axs[0, 2], "No shared rays", y=0.1)
            handles = [
                Line2D([], [], color=color(j), lw=3, label=label(ct.names[j]))
                for j in subset
            ]
            f.legend(
                handles=handles,
                loc="lower left",
                bbox_to_anchor=(0.024, 0.086, 0.952, 0.14),
                mode="expand",
                fontsize=9,
                ncol=4,
                frameon=True,
                framealpha=1,
                facecolor="#122C3E",
                edgecolor="none",
                labelcolor="white",
            )
            f.text(
                0.026,
                0.04,
                "Shared rays    /    Cyan = both     •     Red = missed     •     Amber = extra",
                color=INK,
                size=10,
            )
            save(f, p)
