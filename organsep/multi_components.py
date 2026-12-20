"""CT organ adapters, train-only centroid banks, spatial subbands and anatomy graph."""

import torch
import torch.nn.functional as F
from torch import nn


class OrganHead(nn.Module):
    def __init__(self, k, d):
        super().__init__()
        self.adapter = nn.Parameter(torch.eye(d).repeat(k, 1, 1))
        self.weight = nn.Parameter(torch.randn(k, d) * d**-0.5)
        self.bias = nn.Parameter(torch.zeros(k))

    def forward(self, f):
        # Fuse the linear maps before convolving to avoid a K x D x Z x Y x X tensor.
        w = torch.einsum("kd,kde->ke", self.weight, self.adapter)
        return F.conv3d(f, w[:, :, None, None, None], self.bias)


class Centroids(nn.Module):
    def __init__(self, k, m, d, momentum):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("centers", torch.zeros(k, m, d))
        self.register_buffer("hits", torch.zeros(k, m))
        self.register_buffer("idle", torch.zeros(k, m, dtype=torch.long))

    @torch.no_grad()
    def update(self, values, labels, weight):
        # Spherical k-means with farthest initial seeds. A small class may
        # accumulate fewer than M live centers until it has enough observations.
        k, m, d = self.centers.shape
        if len(values) == 0:
            return
        values = F.normalize(values.detach(), dim=-1)
        weight = weight.detach().clamp_min(1e-6)
        newly = (self.hits == 0) | (self.idle >= 48)
        for key in labels.unique()[newly[labels.unique()].any(1)].tolist():
            sel = labels == key
            pts = values[sel]
            w = weight[sel]
            fresh = newly[key]
            seeds = self.centers[key].clone()
            live = ~fresh
            for j in fresh.nonzero().flatten().tolist()[: len(pts)]:
                first = (
                    (pts @ seeds[live].T).amax(1).argmin() if live.any() else w.argmax()
                )
                seeds[j] = pts[first]
                live[j] = True
            for _ in range(4):
                ids = (pts @ seeds.T).masked_fill(~live, -1e4).argmax(-1)
                mass = F.one_hot(ids, m).float() * w[:, None]
                seeds = torch.where(
                    mass.sum(0)[:, None] > 0, F.normalize(mass.T @ pts, dim=-1), seeds
                )
            self.centers[key] = torch.where(fresh[:, None], seeds, self.centers[key])
            self.hits[key, fresh] = 0
        sim = (values[:, None] * self.centers[labels]).sum(2)
        resp = (sim / 0.08).masked_fill(
            self.centers[labels].norm(dim=-1) < 0.01, -1e4
        ).softmax(-1) * weight[:, None]
        sums = self.centers.new_zeros(k, m, d).index_add_(
            0, labels, resp[:, :, None] * values[:, None]
        )
        counts = self.hits.new_zeros(k, m).index_add_(0, labels, resp)
        active = counts > 1e-4
        momentum = torch.where(self.hits > 0, self.momentum, 0.0)[:, :, None]
        updated = F.normalize(
            momentum * self.centers + (1 - momentum) * F.normalize(sums, dim=-1), dim=-1
        )
        self.centers.copy_(torch.where(active[:, :, None], updated, self.centers))
        self.hits.add_(counts)
        self.idle.add_((counts.sum(-1) > 0)[:, None].long()).masked_fill_(active, 0)


class Bands(nn.Module):
    def __init__(self, d, mode):
        super().__init__()
        self.mode = mode
        h = (
            torch.tensor(
                [[1.0, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]
            ).view(4, 1, 2, 2)
            / 2
        )
        self.register_buffer("haar", h)
        if mode >= 2:
            self.kernels = nn.Parameter(torch.zeros(4, 1, 2, 2))
            self.gate = nn.Conv2d(d, 4, 1)
        if mode >= 3:
            self.condition = nn.Linear(d, 4 * d)
            self.local = nn.Conv2d(d, d, 1)

    def forward(self, z, context, loc):
        b, d, h, w = z.shape
        k = context.shape[1]
        kernel = self.haar if self.mode == 1 else self.haar + 0.25 * self.kernels.tanh()
        bands = F.conv2d(z, kernel.repeat(d, 1, 1, 1), stride=2, groups=d)
        bands = (
            F.interpolate(bands, (h, w), mode="bilinear", align_corners=False)
            .reshape(b, d, 4, h, w)
            .transpose(1, 2)
        )
        if self.mode == 1:
            alpha = z.new_full((b, k, 4, h, w), 0.25)
        else:
            gate = self.gate(z)[:, None]
            if self.mode >= 3:
                query = self.condition(context).view(b, k, 4, d)
                gate = (
                    gate
                    + torch.einsum("bkfd,bdij->bkfij", query, self.local(z)) / d**0.5
                )
                gate = (
                    gate
                    + loc.detach().sigmoid()[:, :, None]
                    * query.mean(-1)[:, :, :, None, None]
                )
            alpha = gate.softmax(2).expand(-1, k, -1, -1, -1)
        agg = (
            alpha
            * torch.einsum("bkd,bfdij->bkfij", F.normalize(context, dim=-1), bands)
        ).sum(2)
        return agg, alpha, bands


class Relations(nn.Module):
    def __init__(self, k, d, mode, overlap):
        super().__init__()
        self.mode, self.overlap = mode, overlap
        self.node = nn.Sequential(nn.Linear(2 * d + 3, d), nn.LayerNorm(d), nn.SiLU())
        self.depth = nn.Linear(d, 1)
        self.qkv = nn.Linear(d, d * 3)
        self.edge = nn.Sequential(nn.Linear(5, d), nn.SiLU(), nn.Linear(d, 2))
        self.update = nn.Linear(d, d)
        if mode == "random":
            self.register_buffer("control", torch.randn(k, k))
        if mode == "mlp":
            budget = sum(
                p.numel() for sub in [self.qkv, self.edge] for p in sub.parameters()
            )
            del self.qkv, self.edge
            hidden = max(1, round((budget - d) / (2 * d + 1)))
            self.control_mlp = nn.Sequential(
                nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, d)
            )

    def forward(self, flat, pool, context, hw, alive):
        b, k, n = flat.shape
        area = flat.sum(-1, keepdim=True).clamp_min(1e-6)
        y, x = torch.meshgrid(
            *[torch.linspace(-1, 1, h, device=flat.device) for h in hw], indexing="ij"
        )
        cent = (flat / area) @ torch.stack([x.flatten(), y.flatten()], 1)
        node = self.node(torch.cat([pool, context, cent, area / n], 2))
        depth = self.depth(node).tanh().squeeze(-1)
        inter = flat @ flat.transpose(1, 2)
        iou = inter / (area + area.transpose(1, 2) - inter).clamp_min(1e-6)
        if self.mode == "mlp":
            return self.update(self.control_mlp(node)), dict(
                graph=torch.zeros_like(iou), depth=depth, overlap=iou, centroid=cent
            )
        q, key, v = self.qkv(node).chunk(3, -1)
        sim = q @ key.transpose(1, 2) / q.size(-1) ** 0.5
        delta = depth[:, :, None] - depth[:, None]
        mass = area.log()
        cues = torch.stack(
            [
                sim,
                iou if self.overlap else iou * 0,
                torch.cdist(cent, cent),
                delta,
                (mass - mass.transpose(1, 2)).squeeze(-1).abs(),
            ],
            -1,
        )
        logits, contact = self.edge(cues).unbind(-1)
        contact = (contact + contact.transpose(1, 2)) / 2
        logits = logits + sim + contact.sigmoid()
        if self.mode == "random":
            logits = self.control[None].expand_as(logits)
        if self.mode == "overlap":
            logits = 4 * iou
        valid = (
            alive[:, :, None]
            & alive[:, None, :]
            & ~torch.eye(k, dtype=torch.bool, device=flat.device)
        )
        alpha = logits.masked_fill(~valid, -1e4).softmax(-1) * valid
        msg = alpha @ v
        return self.update(msg), dict(
            graph=alpha, contact=contact, depth=depth, overlap=iou, centroid=cent
        )


class ConvNeXtFeatures(nn.Module):
    """Trainable ConvNeXt-Tiny comparison from scratch."""

    def __init__(self, d):
        super().__init__()
        from torchvision.models import convnext_tiny

        self.trunk = convnext_tiny(weights=None).features
        self.out = nn.Conv2d(768, d, 1)
        self.resolved_revision = None

    def forward(self, x, hw):
        f = self.out(self.trunk(torch.log1p(x).expand(-1, 3, -1, -1)))
        return F.interpolate(f, hw, mode="bilinear", align_corners=False)
