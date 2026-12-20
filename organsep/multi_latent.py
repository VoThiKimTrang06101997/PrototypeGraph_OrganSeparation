"""Conditional noise prediction in the student's frozen VQ layer-latent space."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .models import block

PARENTS = {"latent": "full", "diffusion": "full", "B11": "B9"}


class LatentDDPM(nn.Module):
    def __init__(self, c, codec):
        super().__init__()
        # Reference only. The codec belongs to the pinned parent checkpoint.
        object.__setattr__(self, "codec", codec)
        self.steps = c.train_noise_steps
        self.reverse = c.reverse_steps
        self.mix = c.refine_mix
        d = c.width * 2
        self.cond = nn.Conv2d(8 + 8 + 3, d, 1)
        self.query = nn.Linear(c.width, d)
        self.time = nn.Sequential(nn.Linear(3, d), nn.SiLU(), nn.Linear(d, d))
        self.denoiser = nn.Sequential(
            block(2, d, d), block(2, d, d), nn.Conv2d(d, 8, 1)
        )
        t = torch.linspace(0, 1, self.steps + 1)
        alpha = torch.cos((t + 0.008) / 1.008 * math.pi / 2).square()
        self.register_buffer("ab", (alpha[1:] / alpha[0]).clamp(0.0001, 0.9999))

    def forward(self, z, t, x, o):
        b, k, d, h, w = z.shape
        u = t.float() / self.steps
        clock = self.time(
            torch.stack([u, torch.sin(math.pi * u), torch.cos(math.pi * u)], 1)
        )
        features = self.query(o["nodes"]) + clock[:, None]
        maps = torch.stack(
            [
                F.adaptive_avg_pool2d(m, (h, w))
                for m in [
                    torch.log1p(x).expand(-1, k, -1, -1),
                    o["frac"],
                    o["support"].sigmoid(),
                ]
            ],
            2,
        )
        cond = torch.cat((z, o["latent"], maps), 2)
        hid = self.cond(cond.flatten(0, 1)) + features.flatten(0, 1)[:, :, None, None]
        return self.denoiser(hid).reshape_as(z)

    def loss(self, o, batch):
        x = batch["x"]
        with torch.no_grad():
            target = F.avg_pool2d(batch["y"] / x.clamp_min(1e-6), 4)
            z = self.codec.quantize(self.codec.encode(target))[0]
        t = torch.randint(self.steps, (len(x),), device=x.device)
        a = self.ab[t, None, None, None, None]
        eps = torch.randn_like(z)
        noisy = a.sqrt() * z + (1 - a).sqrt() * eps
        pred = self(noisy, t, x, o)
        weight = batch["valid"] * (0.25 + (target.amax((-2, -1)) > 1e-5).float())
        return (
            (pred - eps).square().mean((2, 3, 4)) * weight
        ).sum() / weight.sum().clamp_min(1)

    def decode(self, z, x, o):
        z = self.codec.quantize(z)[0]
        scores = F.interpolate(
            self.codec.decode(z),
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        scores = scores * o["alive"][:, :, None, None]
        candidate = scores / scores.sum(1, keepdim=True).clamp_min(1e-7)
        return x * torch.lerp(o["frac"], candidate, self.mix)

    @torch.no_grad()
    def sample(self, x, o, seed, trace=False):
        gen = torch.Generator(device=x.device).manual_seed(seed)
        z = torch.randn(o["latent"].shape, device=x.device, generator=gen)
        indices = (
            torch.linspace(self.steps - 1, 0, self.reverse).round().long().tolist()
        )
        frames = {}
        for j, t in enumerate(indices):
            a = self.ab[t]
            eps = self(z, torch.full((len(x),), t, device=x.device), x, o)
            clean = ((z - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-3, 3)
            if trace and j + 1 in {
                1,
                round(self.reverse * 0.25),
                round(self.reverse * 0.5),
                round(self.reverse * 0.75),
                self.reverse,
            }:
                frames[j + 1] = self.decode(clean, x, o).cpu()
            if j + 1 < len(indices):
                nxt = self.ab[indices[j + 1]]
                z = nxt.sqrt() * clean + (1 - nxt).sqrt() * eps
        return self.decode(clean, x, o), frames
