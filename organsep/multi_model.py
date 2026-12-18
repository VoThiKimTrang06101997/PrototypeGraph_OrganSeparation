"""Single-view anatomy separation. No ground-truth masks enter the student forward pass."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .extensions import CLIP_ID, VQGAN, FrozenVision, display
from .models import Teacher3D, block
from .multi_config import FAMILIES, GROUP


def up(a, hw):
    return F.interpolate(a, size=hw, mode="bilinear", align_corners=False)


def teacher_model(c):
    net = Teacher3D(c.width)
    net.head = nn.Conv3d(c.width, c.k, 1)
    return net


class AnatomyText(nn.Module):
    """Frozen CLIP prompts, with patch-level similarity on a common detector grid."""

    def __init__(self, names, width, rev):
        super().__init__()
        from transformers import CLIPModel, CLIPProcessor

        self.model = (
            CLIPModel.from_pretrained(CLIP_ID, revision=rev)
            .eval()
            .requires_grad_(False)
        )
        self.resolved_revision = getattr(self.model.config, "_commit_hash", None) or rev
        p = CLIPProcessor.from_pretrained(CLIP_ID, revision=self.resolved_revision)
        self.side = int(self.model.config.vision_config.image_size)
        for n in ("mean", "std"):
            self.register_buffer(
                n,
                torch.tensor(getattr(p.image_processor, "image_" + n)).reshape(
                    1, 3, 1, 1
                ),
            )
        prompts = [
            "an X-ray projection of the " + s.replace("_", " ")
            if s != "residual"
            else "other anatomy in an X-ray projection"
            for s in names
        ]
        with torch.no_grad():
            tokens = p.tokenizer(prompts, padding=True, return_tensors="pt")
            text = self.model.text_projection(
                self.model.text_model(**tokens).pooler_output
            )
        self.register_buffer("text", F.normalize(text.float(), dim=-1))
        self.adapt = nn.Linear(text.size(1), width)

    def forward(self, x, hw):
        self.model.eval()
        with torch.no_grad():
            v = self.model.vision_model
            inp = (
                up(display(x).expand(-1, 3, -1, -1), (self.side, self.side)) - self.mean
            ) / self.std
            r = v(pixel_values=inp).last_hidden_state[:, 1:]
            z = F.normalize(
                self.model.visual_projection(v.post_layernorm(r)).float(), dim=-1
            )
            n = math.isqrt(z.size(1))
            sim = (
                (z @ self.text.T).transpose(1, 2).reshape(len(x), len(self.text), n, n)
            )
        return self.adapt(self.text), up(sim, hw)


class OrganVQ(nn.Module):
    """Shared spatial codec and an independent trainable dictionary per anatomy."""

    def __init__(self, k, codes, dim=8):
        super().__init__()
        base = VQGAN(c=dim, n_codes=codes)
        self.encoder = base.encoder
        self.decoder = base.decoder
        self.book = nn.Parameter(torch.randn(k, codes, dim) * 0.15)
        self.k = k

    def forward(self, x):
        b, k, h, w = x.shape
        z = self.encoder(x.reshape(b * k, 1, h, w))
        _, d, a, t = z.shape
        flat = z.reshape(b, k, d, a * t).permute(1, 0, 3, 2).reshape(k, -1, d)
        dist = (
            flat.square().sum(-1, keepdim=True)
            - 2 * torch.bmm(flat, self.book.transpose(1, 2))
            + self.book.square().sum(-1).unsqueeze(1)
        )
        ids = dist.argmin(-1)
        q = self.book[torch.arange(k, device=z.device)[:, None], ids]
        loss = (
            ((flat.detach() - q).square() + 0.25 * (flat - q.detach()).square())
            .mean(-1)
            .reshape(k, b, a * t)
            .mean(-1)
            .T
        )
        value = (
            (flat + (q - flat).detach())
            .reshape(k, b, a, t, d)
            .permute(1, 0, 4, 2, 3)
            .reshape_as(z)
        )
        rec = self.decoder(value).reshape(b, k, h, w)
        return rec, loss, ids.reshape(k, b, a, t).transpose(0, 1)


class MultiStudent(nn.Module):
    """U-Net with family/organ/part prototypes and image-dependent cross-organ attention."""

    def __init__(self, c, enabled, variant="full", revisions=None):
        super().__init__()
        k, d = c.k, c.width
        self.variant = variant
        self.k = k
        self.use_kd = variant not in ("baseline", "no_kd")
        self.use_graph = variant not in ("baseline", "no_graph")
        self.use_proto = variant not in ("baseline", "no_proto")
        self.npart = 1 if variant == "single_proto" else c.parts
        self.register_buffer("enabled", torch.tensor(enabled, dtype=torch.bool))
        self.register_buffer("family", torch.tensor([GROUP[n] for n in c.names]))
        self.enc = block(2, 1, d)
        self.mid = block(2, d, 2 * d)
        self.bottleneck = block(2, 2 * d, d)
        self.d2 = block(2, 3 * d, d)
        self.d1 = block(2, 2 * d, d)
        self.out = nn.Conv2d(d, 3 * k, 1)
        self.spatial = nn.Conv2d(d, k, 1)
        self.presence = nn.Linear(d, k)
        self.kd_map = nn.Conv2d(d, d, 1) if self.use_kd else None
        self.query = nn.Parameter(torch.randn(k, d) * 0.15)
        if self.use_proto:
            self.parents = nn.Parameter(torch.randn(len(FAMILIES) + 1, d) * 0.08)
            self.parts = nn.Parameter(torch.randn(k, self.npart, d) * 0.12)
        if self.use_graph:
            self.node = nn.Sequential(
                nn.Linear(2 * d + 3, d), nn.LayerNorm(d), nn.SiLU()
            )
            self.qkv = nn.Linear(d, 3 * d)
            self.update = nn.Linear(d, d)
        self.freq = variant not in ("baseline", "no_frequency")
        if self.freq:
            self.gates = nn.Linear(d, 4)
            self.register_buffer(
                "haar",
                torch.tensor(
                    [
                        [[1.0, 1.0], [1.0, 1.0]],
                        [[1.0, -1.0], [1.0, -1.0]],
                        [[1.0, 1.0], [-1.0, -1.0]],
                        [[1.0, -1.0], [-1.0, 1.0]],
                    ]
                )[:, None]
                / 2,
            )
        rev = revisions or {}
        self.vision = (
            FrozenVision(c.backbone, d, rev.get("vision", c.vision_revision))
            if c.backbone != "cnn" and variant not in ("baseline", "no_vision")
            else None
        )
        self.vlm = (
            AnatomyText(c.names, d, rev.get("clip", c.clip_revision))
            if c.clip and variant not in ("baseline", "no_clip")
            else None
        )
        self.codec = (
            OrganVQ(k, c.codes) if variant not in ("no_vq", "baseline") else None
        )
        self.revisions = {
            "vision": getattr(self.vision, "resolved_revision", None),
            "clip": getattr(self.vlm, "resolved_revision", None),
        }

    def forward(self, x):
        b, _, h, w = x.shape
        gray = torch.log1p(x) / 3
        e = self.enc(gray)
        mid = self.mid(F.avg_pool2d(e, 2))
        z = self.bottleneck(F.avg_pool2d(mid, 2))
        hw = z.shape[-2:]
        if self.vision is not None:
            z = z + self.vision(x, hw)
        dec = self.d2(torch.cat([mid, up(z, mid.shape[-2:])], 1))
        fine = self.d1(torch.cat([e, up(dec, (h, w))], 1))
        raw, support, scale = self.out(fine).chunk(3, 1)
        presence = self.presence(z.mean((-2, -1)))
        loc = self.spatial(z)
        result = {}
        if self.variant != "baseline":
            q = self.query
            nz = F.normalize(z, dim=1)
            if self.vlm is not None:
                text, sim = self.vlm(x, hw)
                q = q + 0.15 * text
                loc = loc + 0.5 * sim
                result["text"] = sim
            if self.use_proto:
                q = q + self.parents[self.family]
                bank = F.normalize(q[:, None] + self.parts, dim=-1)
                scores = 8 * torch.einsum("kmd,bdij->bkmij", bank, nz)
                part = scores.softmax(2)
                loc = loc + 0.25 * (part * scores).sum(2)
                result.update(part=part, part_logits=scores, bank=bank)
            weights = loc.sigmoid() * self.enabled[None, :, None, None]
            flat = weights.flatten(2)
            area = flat.sum(2, keepdim=True).clamp_min(1e-6)
            pool_weights = flat / area
            result["attention"] = pool_weights.view_as(loc)
            pooled = torch.bmm(pool_weights, z.flatten(2).transpose(1, 2))
            context = q[None].expand(b, -1, -1)
            if self.use_graph:
                yy, xx = torch.meshgrid(
                    torch.linspace(-1, 1, hw[0], device=x.device),
                    torch.linspace(-1, 1, hw[1], device=x.device),
                    indexing="ij",
                )
                cent = (flat / area) @ torch.stack((xx.ravel(), yy.ravel()), 1)
                nodes = self.node(
                    torch.cat((pooled, context, cent, area / flat.size(-1)), 2)
                )
                inter = torch.bmm(flat, flat.transpose(1, 2))
                iou = inter / (area + area.transpose(1, 2) - inter).clamp_min(1e-6)
                qa, ka, val = self.qkv(nodes).chunk(3, -1)
                edges = torch.bmm(qa, ka.transpose(1, 2)) / math.sqrt(z.size(1))
                if self.variant == "no_cross":
                    edges = torch.zeros_like(edges)
                if self.variant != "no_overlap":
                    edges = edges + torch.log1p(10 * iou)
                mask = (
                    torch.eye(self.k, device=x.device, dtype=torch.bool)[None]
                    | ~self.enabled[None, None, :]
                )
                alpha = edges.masked_fill(mask, -1e4).softmax(-1)
                context = context + self.update(torch.bmm(alpha, val))
                result.update(graph=alpha * self.enabled[None, :, None], overlap=iou)
            loc = loc + 3 * torch.einsum(
                "bkd,bdij->bkij", F.normalize(context, dim=-1), nz
            )
            if self.freq:
                bands = F.avg_pool2d(F.conv2d(gray, self.haar, stride=2), 2)
                bands = (
                    bands / (bands.square().mean((-1, -2), keepdim=True) + 1e-5).sqrt()
                )
                gates = self.gates(context).softmax(-1)
                loc = loc + 0.2 * torch.einsum("bkq,bqij->bkij", gates, bands)
                result["gates"] = gates
            if self.use_kd:
                result["kd"] = self.kd_map(z)
        local = up(loc, (h, w))
        support = support + local
        logits = (
            raw
            + local
            + F.logsigmoid(support)
            + 0.5 * F.logsigmoid(presence[:, :, None, None])
        )
        logits = logits.masked_fill(~self.enabled[None, :, None, None], -1e4)
        if self.codec is not None:
            coarse = F.avg_pool2d(logits.softmax(1), 4)
            rec, commit, ids = self.codec(coarse)
            logits = logits + 0.25 * up(rec - coarse, (h, w))
            result.update(recon=rec, commit=commit, ids=ids, coarse=coarse)
        frac = logits.softmax(1)
        if "attention" not in result:
            result["attention"] = loc.flatten(2).softmax(-1).view_as(loc)
        result.update(
            layers=frac * x,
            frac=frac,
            support=support,
            presence=presence,
            log_scale=scale.clamp(-7, 1),
            features=z,
        )
        return result


class ResidualDiffusion(nn.Module):
    """Velocity prediction on fractional residuals, with a bounded DDIM correction."""

    def __init__(self, c, enabled):
        super().__init__()
        self.steps = c.train_noise_steps
        self.reverse = c.reverse_steps
        self.mix = c.refine_mix
        self.register_buffer("enabled", torch.tensor(enabled, dtype=torch.bool))
        t = torch.linspace(0, 1, self.steps + 1)
        ab = torch.cos((t + 0.008) / 1.008 * math.pi / 2).square()
        self.register_buffer("ab", (ab[1:] / ab[0]).clamp(1e-5, 1 - 1e-5))
        d = 2 * c.width
        self.inp = nn.Conv2d(5 * c.k + 1, d, 1)
        self.time = nn.Sequential(nn.Linear(3, d), nn.SiLU(), nn.Linear(d, d))
        self.body = nn.Sequential(block(2, d, d), block(2, d, d))
        self.out = nn.Conv2d(d, c.k, 1)

    def condition(self, x, o):
        f = F.avg_pool2d(o["frac"], 4)
        uncertainty = F.avg_pool2d(o["log_scale"].exp(), 4)
        return torch.cat(
            (
                f,
                o.get("recon", f),
                uncertainty,
                F.avg_pool2d(o["support"].sigmoid(), 4),
                F.avg_pool2d(torch.log1p(x), 4),
            ),
            1,
        )

    def forward(self, z, cond, t):
        u = t.float() / self.steps
        time = self.time(
            torch.stack([u, torch.sin(math.pi * u), torch.cos(math.pi * u)], 1)
        )
        f = self.inp(torch.cat((cond, z), 1)) + time[:, :, None, None]
        return self.out(self.body(f) + f)

    def loss(self, o, batch):
        x = batch["x"]
        gt = batch["y"] / x.clamp_min(1e-6)
        target = F.avg_pool2d(gt - o["frac"], 4)
        t = torch.randint(self.steps, (len(x),), device=x.device)
        a = self.ab[t, None, None, None]
        eps = torch.randn_like(target)
        xt = a.sqrt() * target + (1 - a).sqrt() * eps
        velocity = a.sqrt() * eps - (1 - a).sqrt() * target
        pred = self(xt, self.condition(x, o), t)
        weight = (1 + 4 * (F.max_pool2d(batch["y"], 4) > 1e-4).float()) * batch[
            "valid"
        ][:, :, None, None]
        return ((pred - velocity).square() * weight).sum() / weight.sum().clamp_min(1)

    @torch.no_grad()
    def sample(self, x, o, seed, trace=False):
        cond = self.condition(x, o)
        gen = torch.Generator(device=x.device).manual_seed(seed)
        z = torch.randn(
            (len(x), len(self.enabled), *cond.shape[-2:]),
            device=x.device,
            generator=gen,
        )
        steps = torch.linspace(self.steps - 1, 0, self.reverse).round().long().tolist()
        frames = {}

        def apply(delta):
            base = o["frac"]
            sigma = o["log_scale"].exp()
            gate = sigma / (sigma + 0.08)
            candidate = (base + gate * up(delta, x.shape[-2:])).clamp_min(
                0
            ) * self.enabled[None, :, None, None]
            den = candidate.sum(1, keepdim=True)
            candidate = torch.where(den > 1e-7, candidate / den.clamp_min(1e-7), base)
            return torch.lerp(base, candidate, self.mix) * x

        for j, t in enumerate(steps):
            a = self.ab[t]
            v = self(z, cond, torch.full((len(z),), t, device=x.device))
            delta = (a.sqrt() * z - (1 - a).sqrt() * v).clamp(-1, 1)
            noise = (1 - a).sqrt() * z + a.sqrt() * v
            if j + 1 < len(steps):
                nxt = self.ab[steps[j + 1]]
                z = nxt.sqrt() * delta + (1 - nxt).sqrt() * noise
            if trace and j + 1 in {
                1,
                round(self.reverse * 0.25),
                round(self.reverse * 0.5),
                round(self.reverse * 0.75),
                self.reverse,
            }:
                frames[j + 1] = apply(delta).cpu()
        return apply(delta), frames
