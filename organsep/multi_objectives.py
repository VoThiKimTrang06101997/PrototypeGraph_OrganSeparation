"""Training-only source supervision. Foreground rays may have several compatible sources."""

import torch
import torch.nn.functional as F


def avg(v, w):
    return (v * w).sum() / w.sum().clamp_min(1e-7)


def cosine(u, v):
    return 1 - F.cosine_similarity(u, v, dim=-1)


def draw(mask, n):
    flat = mask.flatten(2)
    s = torch.rand(flat.shape, device=mask.device).masked_fill(~flat, -1.0)
    values, indices = s.topk(min(n, s.size(-1)), dim=-1)
    b, k, j = (values >= 0).nonzero(as_tuple=True)
    y, x = indices[b, k, j] // mask.size(-1), indices[b, k, j] % mask.size(-1)
    return b, k, y, x


def info_nce(a, p, k, ray, c, semantic=True):
    # Identical transformed coordinates are positives. Other patches of the
    # same anatomy can only be positives for semantic identity, never source ID.
    if not len(k):
        return a.sum() * 0
    a, p = F.normalize(a, dim=-1), F.normalize(p, dim=-1)
    losses = []
    for j in range(0, len(k), 256):
        sl = slice(j, j + 256)
        score = a[sl] @ p.T / c.temperature
        same = k[sl, None] == k[None, :]
        common = ray[sl, None] == ray[None, :]
        pos = same if semantic else same & common
        neg = ~same & ~common
        hard = (
            score.masked_fill(~neg, -1e4).topk(min(c.hard_negatives, len(k)), 1).values
        )
        logpos = score.masked_fill(~pos, -1e4).logsumexp(-1)
        losses.append(torch.logaddexp(logpos, hard.logsumexp(-1)) - logpos)
    return torch.cat(losses).mean()


def prototypes(c, net, o, b, aug):
    fg = F.max_pool2d(b["y"], 4) > c.min_ray
    fg = fg & b["valid"][:, :, None, None]
    # Residual is heterogeneous and is not a reliable negative.
    fg[:, -1] = False
    i, k, y, x = draw(fg, c.contrast_samples)
    if len(i) == 0:
        return {}
    mass = F.avg_pool2d(b["y"], 4)
    frac = mass / mass.sum(1, keepdim=True).clamp_min(1e-6)
    wt = frac[i, k, y, x]
    feat = o["features"][i, :, y, x]
    centers = o["bank"]
    p = o["part"][i, k, :, y, x]
    if net.opt.ema:
        net.bank.update(feat, k, wt)
    sim = (F.normalize(feat, dim=-1)[:, None] * centers[k]).sum(-1)
    compact = avg((p * (1 - sim)).sum(1), wt)
    m = p.size(1)
    counts = p.new_zeros(c.k, m).index_add(0, k, p)
    keep = counts.sum(1) > 0
    prop = counts[keep] / counts[keep].sum(-1, keepdim=True).clamp_min(1)
    balance = (prop * (prop * m).clamp_min(1e-6).log()).sum(-1).mean()
    inter = centers[keep] @ centers[keep].transpose(1, 2)
    diversity = (
        F.relu(inter - 0.35).square() * (1 - torch.eye(m, device=k.device))
    ).mean()
    out = dict(compact=compact, balance=balance, diversity=diversity)
    if net.opt.contrast:
        match = aug["features"][i, :, y, x]
        ray = (i * fg.size(-2) + y) * fg.size(-1) + x
        sem = net.semantic(feat)
        out["semantic_nce"] = info_nce(sem, net.semantic(match), k, ray, c)

        def source(f, row):
            return net.identity(f + row["nodes"][i, k]) * row["part"][
                i, k, :, y, x
            ].amax(1, keepdim=True)

        out["source_nce"] = info_nce(
            source(feat, o), source(match, aug), k, ray, c, False
        )
        # Do not use any organ verified on the anchor ray as a negative.
        allowed = keep[None, :] & b["valid"][i] & ~fg[i, :, y, x]
        allowed.scatter_(1, k[:, None], True)
        logits = (
            F.normalize(feat, dim=1) @ centers.flatten(0, 1).T / c.temperature
        ).reshape(len(i), c.k, m)
        out["proto_nce"] = F.cross_entropy(
            logits.logsumexp(-1).masked_fill(~allowed, -1e4), k
        )
        out["part_consistency"] = F.kl_div(
            aug["part"][i, k, :, y, x].clamp_min(1e-7).log(),
            p.detach(),
            reduction="batchmean",
        )
    return out


def distill(c, net, o, b):
    """KD1 pooled, KD2 per-source ray, KD3 fraction, KD4 joint part,
    KD5 source CRD, KD6 relation and KD7 optional objectives."""
    a = net.opt
    mass = b["mass"]
    valid = b["valid"]
    good = (mass > c.min_ray) & valid[:, :, None, None]
    feat = o["kd"].permute(0, 2, 3, 1)
    node = net.adapter(o["nodes"])
    st = net.adapter(o["pool"]) + node
    teach = b["tokens"]
    visible = good.flatten(2).any(2)
    out = {}
    if a.kd == 1 or c.semantic_npz:
        out["pooled"] = avg(cosine(st, teach), visible)
    if a.kd == 1:
        return out
    i, k, y, x = torch.where(good)
    if not len(i):
        return out
    weight = mass / mass.sum(1, keepdim=True).clamp_min(1e-6)
    target = b["ray"][i, k, y, x]
    student = feat[i, y, x] + node[i, k]
    w = weight[i, k, y, x]
    out["ray"] = avg((student - target).square().mean(-1), w)
    if a.frequency == 4:
        filtered = (o["bands"][i, :, :, y, x] * o["gates"][i, k, :, y, x, None]).sum(1)
        out["filter_kd"] = avg(
            (net.filter_map(filtered) + node[i, k] - target).square().mean(-1), w
        )
    if a.kd >= 3:
        # Use the high resolution reference for the allocation loss. With
        # incomplete labels, skip rays carrying any unknown contribution.
        fg = b["x"] > c.min_ray
        gt = b["y"] / b["x"].clamp_min(1e-6)
        known = (gt * valid[:, :, None, None]).sum(1, keepdim=True) > 0.999
        kl = gt * (gt.clamp_min(1e-7).log() - o["frac"].clamp_min(1e-7).log())
        out["fraction_kl"] = avg(kl.sum(1, keepdim=True), fg & known)
    if a.kd >= 4 and a.protos:
        net.teacher_bank.update(target, k, w)
        # KL on joint (organ,part) decomposes into KL(k) plus E_r KL(m|k).
        bank = net.teacher_bank.centers[k]
        resp = (F.normalize(target, dim=-1)[:, None] * bank).sum(-1) / c.temperature
        resp = resp.masked_fill(bank.norm(dim=-1) < 1e-5, -1e4).softmax(-1)
        logp = o["part"][i, k, :, y, x].clamp_min(1e-7).log()
        out["part_kl"] = avg(F.kl_div(logp, resp, reduction="none").sum(-1), w)
    if a.kd >= 5:
        real = good.clone()
        real[:, -1] = False
        u, v, r, s = draw(real, c.contrast_samples)
        ray = (u * mass.size(-2) + r) * mass.size(-1) + s
        out["crd"] = info_nce(
            feat[u, r, s] + node[u, v], b["ray"][u, v, r, s], v, ray, c, False
        )
    if a.kd >= 6 and "contact" in o:
        pair = (
            visible[:, :, None]
            & visible[:, None, :]
            & ~torch.eye(c.k, device=i.device, dtype=torch.bool)
        )

        def affinity(g):
            norm = F.normalize(g, dim=-1)
            return norm @ norm.transpose(1, 2)

        out["relation"] = avg((affinity(st) - affinity(teach)).square(), pair)
        out["contact"] = avg(
            F.binary_cross_entropy_with_logits(
                o["contact"], b["contact"], reduction="none"
            ),
            pair,
        )
        depth = (mass * b["depth"]).sum((2, 3)) / mass.sum((2, 3)).clamp_min(1e-6)
        out["depth"] = avg((depth - o["depth"]).abs(), visible)
    if a.extra == "cwd":
        # spatial categorical distribution for each supported organ-channel
        values = []
        for u, v in visible.nonzero().tolist():
            m = good[u, v]
            q, t = feat[u][m] + node[u, v], b["ray"][u, v][m]
            values.append(
                F.kl_div(q.T.log_softmax(1), t.T.softmax(1), reduction="batchmean")
            )
        out["cwd"] = torch.stack(values).mean()
    if a.extra == "mgd":
        keep = torch.rand_like(o["kd"][:, :1]) > 0.5
        pred = net.generator(o["kd"] * keep)
        out["mgd"] = avg((pred[i, :, y, x] + node[i, k] - target).square().mean(-1), w)
    return out
