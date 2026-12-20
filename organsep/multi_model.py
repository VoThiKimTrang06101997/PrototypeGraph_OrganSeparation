"""Single-view anatomy separation. No ground-truth masks enter the student forward pass."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .extensions import CLIP_ID, VQGAN, FrozenVision, display
from .models import Teacher3D, block
from .multi_components import Bands, Centroids, ConvNeXtFeatures, OrganHead, Relations
from .multi_config import FAMILIES, GROUP
from .multi_plan import methods


def up(a, hw):
    return F.interpolate(a, size=hw, mode="bilinear", align_corners=False)


def teacher_model(c):
    net = Teacher3D(c.width)
    net.head = OrganHead(c.k, c.width)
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

    def encode(self, x):
        b, k, h, w = x.shape
        return self.encoder(x.reshape(b * k, 1, h, w)).reshape(b, k, -1, h // 4, w // 4)

    def decode(self, z):
        b, k, d, a, t = z.shape
        return self.decoder(z.flatten(0, 1)).reshape(b, k, a * 4, t * 4)

    def quantize(self, z):
        b, k = z.shape[:2]
        z = z.flatten(0, 1)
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
        return value.unflatten(0, (b, k)), loss, ids.reshape(k, b, a, t).transpose(0, 1)

    def forward(self, x, hybrid=True):
        z = self.encode(x)
        q, loss, ids = self.quantize(z)
        if not hybrid:
            q = z
        return self.decode(q), loss, ids, z, q


class MultiStudent(nn.Module):
    """At deployment the only required input is a single calibrated projection."""

    def __init__(self, c, enabled, variant="full", revisions=None):
        super().__init__()
        self.variant = variant
        self.opt = a = methods(c)[variant]
        k, d = c.k, c.width
        self.k = k
        self.use_kd = bool(a.kd)
        self.npart = a.protos
        self.register_buffer("enabled", torch.tensor(enabled, dtype=torch.bool))
        self.register_buffer("family", torch.tensor([GROUP[n] for n in c.names]))
        self.enc = block(2, 1, d)
        self.mid = block(2, d, d * 2)
        self.bottleneck = block(2, d * 2, d)
        self.d2 = block(2, 3 * d, d)
        self.d1 = block(2, 2 * d, d)
        self.out = nn.Conv2d(d, 3 * k, 1)
        self.spatial = nn.Conv2d(d, k, 1)
        self.presence = nn.Linear(d, k)
        self.query = nn.Parameter(torch.randn(k, d) * 0.15)
        self.coord = nn.Conv2d(d, k, 1)
        if a.decoder == "matched":
            # Match the B7 parameter budget to the nearest whole pointwise channel.
            with torch.random.fork_rng(devices=[]):
                reference = MultiStudent(c, enabled, "B7")
            budget = sum(p.numel() for p in reference.parameters()) - sum(
                p.numel() for p in self.parameters()
            )
            hidden = max(1, round((budget - d) / (2 * d + 1)))
            self.capacity = nn.Sequential(
                nn.Conv2d(d, hidden, 1), nn.SiLU(), nn.Conv2d(hidden, d, 1)
            )
        if a.decoder == "robust":
            self.correction = nn.Conv2d(d, 1, 1)
        if a.protos:
            self.parents = nn.Parameter(torch.randn(len(FAMILIES) + 1, d) * 0.08)
            self.parts = nn.Parameter(torch.randn(k, a.protos, d) * 0.1)
            self.bank = Centroids(k, a.protos, d, c.momentum)
        if a.contrast:
            self.semantic = nn.Linear(d, d)
            self.identity = nn.Linear(d, d)
        if a.graph != "off":
            self.relations = Relations(k, d, a.graph, a.overlap)
        if a.frequency:
            self.bands = Bands(d, a.frequency)
        if a.prompt:
            self.prompt_encoder = nn.Sequential(
                nn.Conv2d(1, d, 3, padding=1), nn.SiLU(), nn.Conv2d(d, 1, 1, bias=False)
            )
        if self.use_kd:
            self.kd_map = nn.Conv2d(d, d, 1)
            self.adapter = nn.Linear(d, d)
            self.filter_map = nn.Linear(d, d)
            if a.kd >= 4 and a.protos:
                self.teacher_bank = Centroids(k, a.protos, d, c.momentum)
            if a.extra == "mgd":
                self.generator = block(2, d, d)
        if a.deform:
            self.field = nn.Conv2d(d, 2, 3, padding=1)
        if a.multiview:
            self.side = c.volume_side
            self.lift = nn.Sequential(
                nn.Linear(2 * d + 2, d * 2), nn.SiLU(), nn.Linear(d * 2, self.side**3)
            )
        rev = revisions or {}
        self.vision = (
            ConvNeXtFeatures(d)
            if a.vision == "convnext"
            else FrozenVision(a.vision, d, rev.get("vision", c.vision_revision))
            if a.vision != "cnn"
            else None
        )
        self.vlm = (
            AnatomyText(c.names, d, rev.get("clip", c.clip_revision))
            if a.text
            else None
        )
        self.codec = OrganVQ(k, c.codes) if a.vq != "off" else None
        if self.codec is not None:
            self.fuse = nn.Conv2d(16, 1, 1)
            self.image_codec = VQGAN(c=8, n_codes=c.codes)
            self.hybrid = nn.Conv2d(16, d, 1)
        self.revisions = {
            "vision": getattr(self.vision, "resolved_revision", None),
            "clip": getattr(self.vlm, "resolved_revision", None),
        }

    def latent_volume(self, o, angle):
        t = torch.deg2rad(angle)
        pose = torch.stack([t.sin(), t.cos()], -1)[:, None].expand(-1, self.k, -1)
        z = self.lift(torch.cat([o["pool"], o["nodes"], pose], -1))
        return (
            F.softplus(z.reshape(len(z), self.k, self.side, self.side, self.side) - 4)
            * o["alive"][:, :, None, None, None]
        )

    def forward(self, x, prompts=None, known_absent=None, progress=1.0):
        b, _, h, w = x.shape
        a = self.opt

        def phase(start):
            return min(1.0, max(0.0, (progress - start) / 0.12)) if a.stage else 1.0

        alive = self.enabled[None].expand(b, -1)
        if known_absent is not None:
            if known_absent.shape != alive.shape or known_absent[:, -1].any():
                raise ValueError(
                    "Use [batch, sources] absence flags and keep residual available"
                )
            alive = alive & ~known_absent.bool()
        gray = torch.log1p(x.clamp_min(0)) / 3
        e = self.enc(gray)
        mid = self.mid(F.avg_pool2d(e, 2))
        z = self.bottleneck(F.avg_pool2d(mid, 2))
        hw = z.shape[-2:]
        if self.vision is not None:
            z = z + self.vision(x, hw)
        if a.decoder == "matched":
            z = z + self.capacity(z)
        r = {}
        if self.codec is not None:
            mixed = display(x)
            ze = self.image_codec.encode(mixed)
            if a.vq == "hybrid":
                zq, loss, ids = self.image_codec.quantize(ze)
                r["mixed_codes"] = ids
            else:
                zq, loss = ze, ze.new_zeros(())
            r["mixed_commit"] = loss
            r["mixed_recon"] = self.image_codec.decode(zq, (h, w))
            z = z + 0.25 * phase(0.08) * self.hybrid(torch.cat((ze, zq), 1))
        dec = self.d2(torch.cat([mid, up(z, mid.shape[-2:])], 1))
        fine = self.d1(torch.cat([e, up(dec, (h, w))], 1))
        raw, support, scale = self.out(fine).chunk(3, 1)
        presence = self.presence(z.mean((-2, -1)))
        loc = self.spatial(z)
        q = self.query
        nz = F.normalize(z, dim=1)
        r.update(features=z, alive=alive)
        if self.vlm is not None:
            text, sim = self.vlm(x, hw)
            q = q + 0.15 * text
            loc = loc + 0.5 * sim
            r["text"] = sim
        if prompts is not None:
            if not a.prompt or prompts.shape != (b, self.k, h, w):
                raise ValueError("Unexpected prompt shape or inactive branch")
            p = up(prompts, hw).flatten(0, 1)[:, None]
            enc = self.prompt_encoder(p) - self.prompt_encoder(torch.zeros_like(p))
            loc = loc + (enc + p).reshape_as(loc)
        if a.protos:
            q = q + self.parents[self.family]
            bank = F.normalize(q[:, None] + self.parts, dim=-1)
            if a.ema:
                bank = F.normalize(
                    bank + 0.65 * self.bank.centers.detach().clone(), dim=-1
                )
            scores = 8 * torch.einsum("kmd,bdij->bkmij", bank, nz)
            part = scores.softmax(2)
            loc = loc + phase(0.08) * 0.25 * (part * scores).sum(2)
            r.update(part=part, part_logits=scores, bank=bank)
        if a.presence:
            loc = loc + 0.5 * (
                self.coord(z.mean(2, keepdim=True))
                + self.coord(z.mean(3, keepdim=True))
            )
        weights = loc.sigmoid() * alive[:, :, None, None]
        flat = weights.flatten(2)
        att = flat / flat.sum(-1, keepdim=True).clamp_min(1e-6)
        pool = att @ z.flatten(2).transpose(1, 2)
        context = q[None].expand(b, -1, -1)
        if a.protos:
            summary = (part * att.reshape_as(loc)[:, :, None]).sum((-2, -1))
            context = context + phase(0.08) * 0.3 * torch.einsum(
                "bkm,kmd->bkd", summary, bank
            )
        if a.graph != "off":
            msg, edges = self.relations(flat, pool, context, hw, alive)
            context = context + phase(0.18) * msg
            r.update(edges)
        if a.protos or a.graph != "off" or a.text:
            loc = loc + 2 * phase(0.08) * torch.einsum(
                "bkd,bdij->bkij", F.normalize(context, dim=-1), nz
            )
        if a.frequency:
            response, gates, bands = self.bands(z, context, loc)
            loc = loc + phase(0.3) * 0.25 * response
            r.update(gates=gates, bands=bands)
        if self.use_kd:
            r["kd"] = self.kd_map(z)
        local = up(loc, (h, w))
        support = support + local
        logits = raw + local
        if a.presence:
            logits = logits + phase(0.25) * (
                F.logsigmoid(support) + F.logsigmoid(presence[:, :, None, None])
            )
        if a.decoder == "mask":
            logits = F.logsigmoid(support)
        disabled = ~alive[:, :, None, None]
        logits = logits.masked_fill(disabled, -1e4)
        if self.codec is not None:
            coarse = F.avg_pool2d(logits.softmax(1), 4)
            rec, commit, ids, cont, quant = self.codec(coarse, a.vq == "hybrid")
            delta = (
                self.fuse(torch.cat([cont, quant], 2).flatten(0, 1))
                .unflatten(0, (b, self.k))
                .squeeze(2)
            )
            logits = logits + phase(0.5) * (
                0.25 * up(rec - coarse, (h, w)) + 0.1 * up(delta, (h, w))
            )
            r.update(
                recon=rec,
                commit=commit,
                ids=ids,
                coarse=coarse,
                latent=quant,
                continuous=cont,
            )
        frac = logits.masked_fill(disabled, -1e4).softmax(1)
        total = x
        if a.decoder == "robust":
            total = (x + 0.15 * self.correction(fine).tanh()).relu()
        layers = (
            frac * total if a.decoder != "direct" else raw.masked_fill(disabled, 0.0)
        )
        if a.decoder == "direct":
            frac = layers / x.clamp_min(1e-4)
        if a.deform:
            r["flow"] = up(self.field(z).tanh(), (h, w)) * 0.06
        r.update(
            layers=layers,
            frac=frac,
            support=support,
            presence=presence,
            null=1 - presence.sigmoid() * alive,
            log_scale=scale.clamp(-5, 3),
            pool=pool,
            nodes=context,
            attention=att.reshape_as(loc),
        )
        return r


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
            sigma = o["log_scale"].exp() / x.clamp_min(0.01)
            gate = sigma / (sigma + 0.08)
            candidate = (base + gate * up(delta, x.shape[-2:])).clamp_min(0) * o[
                "alive"
            ][:, :, None, None]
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
