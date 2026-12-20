"""Independent same-view equivariance, cross-view reprojection and interactive probes."""

import math

import torch
import torch.nn.functional as F

from .geometry import project


def jitter(net, x):
    # A detector-space exposure change leaves the physical ray identity intact.
    y = (x * (1 + 0.02 * torch.randn_like(x))).clamp_min(0)
    return net(y)


def prompts_from_training(b):
    y = b["y"]
    heat = torch.zeros_like(y)
    h, w = y.shape[-2:]
    yy, xx = torch.meshgrid(
        torch.arange(h, device=y.device),
        torch.arange(w, device=y.device),
        indexing="ij",
    )
    for i in range(len(y)):
        positive = (y[i, :-1].flatten(1).amax(1) > 1e-4) & b["valid"][i, :-1]
        keys = positive.nonzero().flatten()
        if not len(keys):
            continue
        k = keys[torch.randint(len(keys), (), device=y.device)]
        coords = (y[i, k] > 1e-4).nonzero()
        if torch.rand(()) < 0.5:
            r, s = coords[torch.randint(len(coords), (), device=y.device)]
            heat[i, k] = torch.exp(
                -((yy - r) ** 2 + (xx - s) ** 2) / max(2.0, 0.001 * h * w)
            )
        else:
            (lo, l), (hi, r) = coords.amin(0), coords.amax(0)
            heat[i, k, lo : hi + 1, l : r + 1] = 1.0
    return heat


def user_prompts(c, details, x):
    """Pixel coordinates are measured from the upper left corner."""
    heat = x.new_zeros(len(x), c.k, *x.shape[-2:])
    absent = torch.zeros((len(x), c.k), device=x.device, dtype=torch.bool)
    yy, xx = torch.meshgrid(
        *[torch.arange(n, device=x.device) for n in x.shape[-2:]], indexing="ij"
    )
    for key in details.get("absent", []):
        absent[:, c.names.index(key)] = True
    for obj in details.get("prompts", []):
        k = c.names.index(obj["label"])
        if absent[:, k].any():
            raise ValueError("Conflicting presence and absence")
        if "point" in obj:
            u, v = obj["point"]
            if not (0 <= u < x.shape[-1] and 0 <= v < x.shape[-2]):
                raise ValueError("Point outside detector")
            mask = torch.exp(
                -((xx - u) ** 2 + (yy - v) ** 2)
                / max(2.0, 0.001 * x.shape[-1] * x.shape[-2])
            )
        else:
            l, t, r, d = obj["box"]
            if not (0 <= l <= r < x.shape[-1] and 0 <= t <= d < x.shape[-2]):
                raise ValueError("Invalid bounding box")
            mask = ((xx >= l) & (xx <= r) & (yy >= t) & (yy <= d)).float()
        heat[:, k] = torch.maximum(heat[:, k], mask)
    return (heat if details.get("prompts") else None), absent


def equivariance(net, b, o):
    x = b["x"]
    # Known detector transform, never a 2D proxy for a change in CT rotation.
    angle = math.pi / 12 * (torch.rand(()).item() * 2 - 1)
    c, s = math.cos(angle), math.sin(angle)
    scale = 0.88 + 0.22 * torch.rand(()).item()
    mat = x.new_tensor([[c, -s, 0], [s, c, 0]])[None].repeat(len(x), 1, 1)
    mat[:, :, :2] *= scale
    mat[:, :, 2].uniform_(-0.1, 0.1)
    if torch.rand(()) < 0.5:
        mat[:, 0, :2] *= -1
    grid = F.affine_grid(mat, x.shape, align_corners=False)
    losses = {}
    if net.opt.deform:
        flow = o["flow"]
        # Only the optional augmentation branch has a displacement field.
        dy = flow.diff(dim=2) * x.size(-2) / 2
        dx = flow.diff(dim=3) * x.size(-1) / 2
        u, v = dx[:, :, :-1], dy[:, :, :, :-1]
        det = (1 + u[:, 0]) * (1 + v[:, 1]) - v[:, 0] * u[:, 1]
        losses.update(
            smooth=dx.square().mean() + dy.square().mean(),
            fold=F.relu(0.1 - det).mean(),
        )
        grid = grid + flow.permute(0, 2, 3, 1)

    def warp(a):
        return F.grid_sample(a, grid, align_corners=False)

    other = net(warp(x))
    inside = (grid.abs() < 0.98).all(-1)[:, None]
    losses["equivariance"] = (
        (other["layers"] - warp(o["layers"].detach())).abs() * inside
    ).mean()
    low = F.interpolate(
        grid.permute(0, 3, 1, 2),
        o["features"].shape[-2:],
        mode="bilinear",
        align_corners=False,
    ).permute(0, 2, 3, 1)
    mapped = F.grid_sample(o["features"].detach(), low, align_corners=False)
    losses["descriptor"] = (
        (1 - F.cosine_similarity(other["features"], mapped, dim=1))
        * (low.abs() < 0.95).all(-1)
    ).mean()
    return losses


def multiview(c, net, b, o, pair):
    other = net(pair["x"])
    va = net.latent_volume(o, b["angle"])
    vb = net.latent_volume(other, pair["angle"])
    losses = []
    # Shared normalized physical box. The learned volume represents opacity per
    # normalized length. The side lengths carry the actual scan aspect ratio.
    for i in range(len(va)):
        size = c.size // 4
        spacing = (pair["extent"][i] / c.volume_side).tolist()
        for volume, tgt in ((va, pair), (vb, b)):
            proj = project(
                volume[i],
                spacing,
                angle=float(tgt["angle"][i]),
                size=size,
                samples=min(48, c.samples),
                chunk=min(c.chunk, 128),
                geometry=c.geometry,
                backend=c.renderer,
            )
            gt = F.avg_pool2d(tgt["y"][i], 4)
            valid = tgt["valid"][i, :, None, None]
            wt = (1 + 10 * (gt > 1e-4)) * valid
            losses.append(((proj - gt).abs() * wt).sum() / wt.sum().clamp_min(1))
    shared = (
        b["valid"]
        & pair["valid"]
        & (b["y"].amax((2, 3)) > 1e-4)
        & (pair["y"].amax((2, 3)) > 1e-4)
    )
    semantic = 1 - F.cosine_similarity(o["pool"], other["pool"], dim=2)
    return dict(
        reproject=torch.stack(losses).mean(),
        volume_consistency=F.l1_loss(va, vb),
        pooled_consistency=(semantic * shared).sum() / shared.sum().clamp_min(1),
    )
