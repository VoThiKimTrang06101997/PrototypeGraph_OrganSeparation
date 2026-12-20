"""Only observed structures contribute direct targets. Overlap is scored per ray."""

import torch
import torch.nn.functional as F

from .multi_auxiliary import equivariance, jitter, multiview, prompts_from_training
from .multi_objectives import distill, prototypes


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


def student_loss(c, net, o, batch, progress, pair=None, perceptual=None):
    a = net.opt

    def ramp(t):
        return min(1.0, max(0.0, (progress - t) / 0.1)) if a.stage else 1.0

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
    scale = o["log_scale"]
    nll = 0.5 * (err.square() * torch.exp(-2 * scale) + 2 * scale + 1.837877)
    uncert = average(mean_on(nll, body), valid)
    named = mask[:, :-1] & valid[:, :-1, None, None]
    overlap = named.sum(1, keepdim=True) >= 2
    inter = average(err[:, :-1], named & overlap)
    physical = (o["layers"].sum(1, keepdim=True) - batch["x"]).abs().mean()
    logs = dict(fg_mae=region, global_l1=global_l1, overlap=inter, physical=physical)
    if net.variant == "sum_only":
        return physical, logs
    if a.decoder == "mask":
        return support, dict(support=support)
    total = region + global_l1
    if a.decoder == "robust":
        total = total + 0.1 * physical
    if a.overlap and a.decoder != "direct":
        total = total + 0.35 * inter
    if a.presence:
        total = total + ramp(0.25) * (0.35 * support + 0.06 * pres)
        logs.update(support_loss=support, presence=pres)
    if a.uncertainty:
        total = total + ramp(0.65) * 0.012 * uncert
        logs["gaussian_nll"] = uncert
    fg = (F.max_pool2d(y, 4) > c.min_ray).float()
    if a.protos and ramp(0.08) > 0:
        aug = jitter(net, batch["x"]) if a.contrast else None
        aux = prototypes(c, net, o, batch, aug)
        total = total + 0.025 * ramp(0.08) * sum(aux.values())
        logs.update(aux)
    if "overlap" in o and a.overlap:
        flat = fg.flatten(2)
        area = flat.sum(-1)
        cross = flat @ flat.transpose(1, 2)
        target = cross / (area[:, None] + area[:, :, None] - cross).clamp_min(1)
        graph = average(
            (o["overlap"] - target).abs(), visible[:, None] & visible[:, :, None]
        )
        total = total + 0.1 * graph * ramp(0.18)
        logs["graph_iou"] = graph
    if a.frequency:
        gates = o["gates"]
        tv = gates.diff(dim=-1).abs().mean() + gates.diff(dim=-2).abs().mean()
        total = total + c.gate_tv * tv
        logs["gate_tv"] = tv
        logs["gate_entropy"] = -(gates * gates.clamp_min(1e-8).log()).sum(2).mean()
    if a.kd and ramp(0.4) > 0:
        terms = distill(c, net, o, batch)
        kd_total = total.new_zeros(())
        for key, val in terms.items():
            onset = {
                "fraction_kl": 0.45,
                "part_kl": 0.50,
                "crd": 0.55,
                "relation": 0.6,
                "contact": 0.6,
                "depth": 0.6,
                "filter_kd": 0.55,
            }.get(key, 0.4)
            kd_total = kd_total + 0.04 * ramp(onset) * val
            logs["kd_" + key] = val
        factor = total.new_ones(())
        if c.balance_kd and kd_total.requires_grad:

            def grad_norm(val):
                grad = torch.autograd.grad(
                    val, o["features"], retain_graph=True, allow_unused=True
                )[0]
                return grad.detach().norm() if grad is not None else val.new_zeros(())

            factor = (grad_norm(total) / (grad_norm(kd_total) + 1e-7)).clamp(0.1, 2.0)
        total = total + kd_total * factor
        logs["kd_gradient_scale"] = factor
    if "recon" in o:
        mixed_loss = F.l1_loss(o["mixed_recon"], -torch.expm1(-batch["x"]))
        total = total + 0.1 * mixed_loss + 0.05 * o["mixed_commit"]
        logs["image_vq"] = mixed_loss
        target = F.avg_pool2d(fraction, 4)
        # Separate teacher forcing for the ground-truth isolated layer codec.
        gt_rec, gt_commit, _, _, _ = net.codec(target, a.vq == "hybrid")
        vqerr = 0.5 * ((o["recon"] - target).abs() + (gt_rec - target).abs())
        recon = average(vqerr.mean((-1, -2)), valid) + average(
            mean_on(vqerr, fg), visible
        )
        commit = (
            average((o["commit"] + gt_commit) * 0.5, valid)
            if a.vq == "hybrid"
            else recon * 0
        )
        total = total + 0.25 * recon + 0.05 * commit
        used = o["ids"].flatten(2).sort(dim=-1).values
        num = (used[:, :, 1:] != used[:, :, :-1]).sum(2).float() + 1
        logs.update(vq_recon=recon, vq_commit=commit, vq_codes=average(num, visible))
        if perceptual is not None and visible.any():
            loss = perceptual(o["recon"][visible][:, None], target[visible][:, None])
            logs["lpips"] = loss
            total = total + 0.05 * loss
    if a.prompt and ramp(0.65) > 0:
        hinted = net(batch["x"], prompts_from_training(batch))
        loss = average(mean_on((hinted["layers"] - y).abs(), mask), visible)
        total = total + 0.15 * ramp(0.65) * loss
        logs["prompt"] = loss
    if a.equiv and ramp(0.65) > 0:
        geo = equivariance(net, batch, o)
        total = total + 0.05 * ramp(0.65) * sum(geo.values())
        logs.update(geo)
    if a.multiview and ramp(0.65) > 0:
        if pair is None:
            raise ValueError("Multi-view training requires at least two distinct poses")
        mv = multiview(c, net, batch, o, pair)
        total = total + 0.08 * ramp(0.65) * sum(mv.values())
        logs.update(mv)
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
    # Learned PatchGAN feature matching supplies a projection-domain perceptual
    # term. LPIPS can be added independently in student_loss.
    true, generated = gt, fake
    feature = gt.new_zeros(())
    for layer in list(disc.net.children())[:-1]:
        true = layer(true)
        generated = layer(generated)
        if isinstance(layer, torch.nn.LeakyReLU):
            feature = feature + F.l1_loss(generated, true.detach())
    return -disc(fake).mean() + feature, d.detach()
