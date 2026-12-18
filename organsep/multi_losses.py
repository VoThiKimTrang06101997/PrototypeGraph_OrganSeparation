"""Only observed structures contribute direct targets. Overlap is scored per ray."""

import torch
import torch.nn.functional as F


def average(values, mask):
    return (values * mask).sum() / mask.sum().clamp_min(1)


def mean_on(x, m):
    return (x * m).sum((-2, -1)) / m.sum((-2, -1)).clamp_min(1)


def teacher_loss(logits, lab, valid):
    b, k = logits.shape[:2]
    keep = valid.gather(1, lab.flatten(1)).view_as(lab)
    if not keep.any():
        return logits.sum() * 0
    # Ignore ambiguous residual voxels on incomplete annotations.
    lp = F.cross_entropy(logits, lab, reduction="none")
    tot = logits.new_zeros(b, k).scatter_add_(
        1, lab.flatten(1), keep.flatten(1).float()
    )
    weights = tot.clamp_min(1).rsqrt().gather(1, lab.flatten(1)).view_as(lp)
    ce = average(lp, weights * keep)
    prob = logits.softmax(1) * keep[:, None]
    mass = prob.flatten(2).sum(2)
    selected = prob.gather(1, lab[:, None]).flatten(1)
    inter = torch.zeros_like(mass).scatter_add_(1, lab.flatten(1), selected)
    return ce + average(1 - 2 * inter / (tot + mass + 1e-6), tot > 0)


def part_loss(o, coarse, visible):
    # Quadrants are relative detector regions. They are not anatomical subpart labels.
    scores = o["part_logits"]
    _, _, m, h, w = scores.shape
    if m == 1:
        return scores.new_zeros(())
    yy, xx = torch.meshgrid(
        torch.arange(h, device=scores.device),
        torch.arange(w, device=scores.device),
        indexing="ij",
    )
    cx = mean_on(xx, coarse)
    cy = mean_on(yy, coarse)
    target = (xx > cx[..., None, None]).long() + 2 * (yy > cy[..., None, None]).long()
    ce = F.cross_entropy(scores.transpose(1, 2), target, reduction="none")
    sim = o["bank"] @ o["bank"].transpose(1, 2)
    diverse = F.relu(sim - 0.35).square() * (1 - torch.eye(m, device=sim.device))
    return average(mean_on(ce, coarse), visible) + average(
        diverse.mean((1, 2)), visible.any(0)
    )


def student_loss(o, batch, variant):
    y = batch["y"]
    valid = batch["valid"]
    mask = y > 1e-4
    present = mask.flatten(2).any(2)
    visible = present & valid
    body = batch["x"] > 1e-4
    err = (o["layers"] - y).abs()
    region = average(mean_on(err, mask), visible)
    global_l1 = average(mean_on(err, body), valid)
    p = o["support"].sigmoid()
    dice = 1 - (2 * (p * mask).sum((-1, -2)) + 1e-6) / (
        p.sum((-1, -2)) + mask.sum((-1, -2)) + 1e-6
    )
    logits = o["support"]
    sup = F.binary_cross_entropy_with_logits(logits, mask.float(), reduction="none")
    support = (
        average(dice, visible)
        + 0.5 * average(sup.mean((-1, -2)), valid)
        + 0.5 * average(mean_on(sup, mask), visible)
    )
    pres = average(
        F.binary_cross_entropy_with_logits(
            o["presence"], present.float(), reduction="none"
        ),
        valid,
    )
    fraction = y / batch["x"].clamp_min(1e-6)
    # Laplace scale in fraction units. The scale estimator does not steer the mean.
    nll = (o["frac"].detach() - fraction).abs() * (-o["log_scale"]).exp() + o[
        "log_scale"
    ]
    uncert = 0.5 * (
        average(mean_on(nll, mask), visible) + average(mean_on(nll, body), valid)
    )
    named = mask[:, :-1] & valid[:, :-1, None, None]
    overlap = named.sum(1, keepdim=True) >= 2
    inter = average(err[:, :-1], named & overlap)
    total = region + global_l1 + 0.35 * support + 0.06 * pres + 0.015 * uncert
    if variant != "no_overlap":
        total = total + 0.35 * inter
    logs = dict(
        fg_mae=region,
        global_l1=global_l1,
        support_loss=support,
        presence=pres,
        overlap=inter,
        scale_nll=uncert,
    )
    fg = (F.max_pool2d(y, 4) > 1e-4).float()
    if "part_logits" in o:
        part = part_loss(o, fg, visible)
        total = total + 0.055 * part
        logs["part"] = part
        p = o["bank"].detach()
        m = p.shape[1]
        if m > 1:
            sim = p @ p.transpose(-1, -2)
            logs["part_cosine"] = average(
                (sim.sum((1, 2)) - m) / (m * (m - 1)), visible.any(0)
            )
    if "overlap" in o and variant != "no_overlap":
        a = fg.flatten(2)
        area = a.sum(-1)
        cross = a @ a.transpose(1, 2)
        target = cross / (area[:, None] + area[:, :, None] - cross).clamp_min(1)
        pair = visible[:, None] & visible[:, :, None]
        graph = average((o["overlap"] - target).abs(), pair)
        total = total + 0.1 * graph
        logs["graph_iou"] = graph
    if "kd" in o:
        # Same ray coordinates and the same source definitions as CT teacher.
        features = o["kd"]
        ray = 1 - F.cosine_similarity(features, batch["ray"], dim=1)
        dense = average(ray, batch["ray"].norm(dim=1) > 1e-6)
        pool = fg.flatten(2)
        vectors = (pool @ features.flatten(2).transpose(1, 2)) / pool.sum(
            2, keepdim=True
        ).clamp_min(1)
        organ = average(
            1 - F.cosine_similarity(vectors, batch["tokens"], dim=2),
            visible & (batch["tokens"].norm(dim=2) > 1e-6),
        )
        total = total + 0.05 * (organ + dense)
        logs.update(ray_kd=dense, organ_kd=organ)
    if "recon" in o:
        target = F.avg_pool2d(fraction, 4)
        vqerr = (o["recon"] - target).abs()
        recon = average(vqerr.mean((-1, -2)), valid) + average(
            mean_on(vqerr, fg), visible
        )
        commit = average(o["commit"], valid)
        total = total + 0.25 * recon + 0.05 * commit
        used = o["ids"].flatten(2).sort(dim=-1).values
        n_codes = (used[:, :, 1:] != used[:, :, :-1]).sum(2).float() + 1
        logs.update(
            vq_recon=recon, vq_commit=commit, vq_codes=average(n_codes, visible)
        )
    return total, logs


def adversarial(disc, o, batch, disc_opt):
    mask = batch["valid"] & (batch["y"].amax((2, 3)) > 1e-4)
    if not mask.any():
        zero = o["recon"].new_zeros(())
        return zero, zero
    gt = F.avg_pool2d(batch["y"] / batch["x"].clamp_min(1e-6), 4)[mask][:, None]
    fake = o["recon"][mask][:, None]
    disc.requires_grad_(True)
    disc_opt.zero_grad(set_to_none=True)
    d = 0.5 * (F.relu(1 - disc(gt)).mean() + F.relu(1 + disc(fake.detach())).mean())
    if not torch.isfinite(d):
        raise FloatingPointError("Discriminator diverged")
    d.backward()
    torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0, error_if_nonfinite=True)
    disc_opt.step()
    disc.requires_grad_(False)
    return -disc(fake).mean(), d.detach()
