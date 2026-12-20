"""Optional CT-only diagnostic from the trained 3D teacher on the prepared grid."""

from itertools import product

import numpy as np
import torch
from tqdm.auto import tqdm

from .checkpoint import restore_model
from .contour_figures import ORG, TEAL, color, panel, plane, save, trace
from .contour_metrics import ratio
from .data import save_npz
from .multi_config import csvout
from .multi_model import teacher_model
from .multi_train import load_weights


def load_teacher(c):
    net = teacher_model(c).to(c.device)
    restore_model(net, load_weights(c, "teacher")["model"])
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def tiled(net, hu, side, device, enabled):
    """Retain only tile interiors. No annotation, mask or crop based on the test subject."""
    halo = max(1, side // 8)
    core = side - 2 * halo
    disabled = ~torch.tensor(enabled, dtype=torch.bool, device=device)
    if core < 1 or not enabled[-1]:
        raise ValueError("Invalid tile or residual flag")
    out = np.empty(hu.shape, dtype=np.uint8)
    pads = [(halo, halo + (-s) % core) for s in hu.shape]
    im = np.pad(hu, pads, constant_values=-1000)
    starts = list(product(*(range(0, s, core) for s in hu.shape)))
    for start in tqdm(starts, desc="3D teacher CT tiles", unit="tile", leave=False):
        tile = im[tuple(slice(j, j + side) for j in start)]
        t = torch.as_tensor(tile, device=device, dtype=torch.float32)[None, None] / 1000
        logits, _ = net(t)
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite CT teacher logits")
        logits[:, disabled] = -torch.inf
        region = tuple(slice(j, min(j + core, s)) for j, s in zip(start, hu.shape))
        inside = tuple(slice(halo, halo + s.stop - s.start) for s in region)
        out[region] = (
            logits[0][(slice(None),) + inside].argmax(0).cpu().numpy().astype(np.uint8)
        )
        del logits
    return out


def evaluate(ct, net, c, enabled, root, sid, window, indices):
    if ct.mode != "Prepared CT":
        raise ValueError("Teacher evaluation uses the prepared label grid")
    pred = tiled(net, ct.hu, c.patch, c.device, enabled)
    ct.prediction = pred
    ct.dice3d = {}
    save_npz(
        root / "teacher_ct.npz",
        prediction=pred,
        labels=np.asarray(ct.names),
        spacing_zyx=ct.spacing,
    )
    ok = ct.valid & np.asarray(enabled, bool)
    # Ignore uncertain target voxels. If residual is unknown the score is partial.
    keep = ok[ct.ids]
    n = len(ct.names)
    ref_count = np.bincount(ct.ids[keep], minlength=n)
    pred_count = np.bincount(pred[keep], minlength=n)
    match = np.bincount(pred[keep & (ct.ids == pred)], minlength=n)
    rows = []
    for j, name in enumerate(ct.names[:-1]):
        dice = ratio(2 * match[j], ref_count[j] + pred_count[j]) if ok[j] else None
        if ok[j]:
            ct.dice3d[j] = dice
        rows.append(
            dict(
                label=name,
                scorable=bool(ok[j]),
                reference_voxels=int(ref_count[j]) if ok[j] else None,
                predicted_voxels=int(pred_count[j]) if ok[j] else None,
                dice_3d=dice,
                scored_grid_fraction=float(keep.mean()),
                residual_valid=bool(ok[-1]),
            )
        )
    csvout(root / "teacher_3d.csv", rows)
    fig, axs = panel(
        2,
        3,
        f"{sid}    /    CT segmentation   •   3D teacher",
        "Upper row = reference masks     /     Lower row = teacher predictions on the same CT slices. Colors follow the reference key.",
        w=4.3,
        h=4.15,
        bottom=0.56,
    )
    for d, i in enumerate(indices or [ct.best(d) for d in range(3)]):
        plane(axs[0, d], ct, d, i, window)
        axs[0, d].set_title(ORG[d], size=11, color=TEAL, weight="bold")
        ax = axs[1, d]
        a, b = np.delete(ct.spacing, d)
        ax.imshow(
            ct.hu.take(i, axis=d)[::-1],
            cmap="gray",
            vmin=window[0] - window[1] / 2,
            vmax=window[0] + window[1] / 2,
            aspect=a / b,
            interpolation="nearest",
        )
        frame = pred.take(i, axis=d)[::-1]
        for j in np.unique(frame):
            if int(j) < n - 1:
                trace(ax, frame == j, color(int(j)), lw=1.0)
    fig.text(
        0.028,
        0.018,
        "The teacher receives CT intensities. Predictions here do not come from the 2D student. Inspect tile seams before interpretation.",
        size=9,
    )
    save(fig, root / "04_ct_teacher.png")
