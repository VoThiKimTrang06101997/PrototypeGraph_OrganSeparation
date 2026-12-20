"""Teacher, train-only CT transfer, supervised student and residual diffusion."""

import copy
import os
import random
import shutil
import time
from collections import defaultdict
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .checkpoint import Journal, atomic_json, atomic_save, batch_indices, restore_model
from .extensions import PatchDiscriminator, Perceptual
from .geometry import attenuation
from .multi_config import digest, read, sha
from .multi_data import (
    commit_npz,
    getview,
    invalidate,
    localfile,
    manifest,
    records,
    sparse_project,
    verified,
    volume,
)
from .multi_latent import PARENTS, LatentDDPM
from .multi_losses import adversarial, student_loss, teacher_loss
from .multi_model import MultiStudent, ResidualDiffusion, teacher_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False


def sample_seed(c, rec):
    return int(digest([c.seed, rec[0], rec[1]])[:8], 16)


def best_path(c, name):
    return c.ck / name / "best.pt"


def load_weights(c, name):
    obj = torch.load(best_path(c, name), map_location="cpu", weights_only=True)
    if (
        obj["data_id"] != manifest(c)["id"]
        or obj["version"] != c.version
        or obj["stage"] != name
    ):
        raise ValueError("Data, source or model identity mismatch")
    if name in PARENTS and obj["parent"] != sha(best_path(c, PARENTS[name])):
        raise ValueError("Diffusion was trained on a different student")
    return obj


def make_student(c, variant="full"):
    path = c.ck / variant / "config.json"
    revisions = read(path).get("revisions") if path.exists() else None
    return MultiStudent(c, manifest(c)["enabled"], variant, revisions).to(c.device)


def load_student(c, variant="full"):
    ck = load_weights(c, variant)
    net = MultiStudent(c, manifest(c)["enabled"], variant, ck["revisions"]).to(c.device)
    restore_model(net, ck["model"])
    return net.eval().requires_grad_(False)


def load_diffusion(c, name="diffusion", student=None):
    if name == "diffusion":
        den = ResidualDiffusion(c, manifest(c)["enabled"])
    else:
        den = LatentDDPM(c, (student or load_student(c, PARENTS[name])).codec)
    restore_model(den, load_weights(c, name)["model"])
    return den.to(c.device).eval().requires_grad_(False)


def paired_view(c, rec, epoch):
    s, i, _ = rec
    if len(c.angles) < 2:
        raise ValueError("Enable more than one training angle or turn off multiview")
    j = (i + 1 + epoch % (len(c.angles) - 1)) % len(c.angles)
    p = getview(c, (s, j, c.angles[j]))
    meta = read(c.data / "volumes" / f"{s}.json")
    extent = torch.tensor(meta["shape"], dtype=torch.float32) * meta["spacing_mm"]
    p["extent"] = extent / extent.norm() * 128.0
    return p


def ct_patch(c, s, step):
    v = volume(c, s)
    hu, lab = v["hu"], v["labels"]
    side = c.patch
    rng = np.random.default_rng(int(digest([c.seed, s, step])[:12], 16))
    classes = np.unique(lab[(lab < c.k - 1) & v["valid"][lab]])
    organ = rng.choice(classes)
    indices = np.flatnonzero(lab == organ)
    pos = np.unravel_index(rng.choice(indices), lab.shape)
    start = [
        int(
            np.clip(i - rng.integers(side // 4, 3 * side // 4 + 1), 0, max(0, n - side))
        )
        for i, n in zip(pos, lab.shape)
    ]
    sl = tuple(slice(i, i + side) for i in start)
    pads = [(0, max(side - n, 0)) for n in lab.shape]
    x = np.pad(hu[sl], pads, constant_values=-1000)
    y = np.pad(lab[sl], pads, constant_values=c.k - 1)
    return {
        "x": torch.from_numpy(x[None]).float() / 1000,
        "lab": torch.from_numpy(y).long(),
        "valid": torch.from_numpy(v["valid"]),
    }


def batch(rows, device):
    return {k: torch.stack([r[k] for r in rows]).to(device) for k in rows[0]}


def kdpath(c, s, i):
    return c.data / "teacher" / s / f"view{i:03d}.npz"


@torch.no_grad()
def cache_teacher(c):
    m = manifest(c)
    ck = load_weights(c, "teacher")
    parent = sha(best_path(c, "teacher"))
    net = teacher_model(c).to(c.device)
    restore_model(net, ck["model"])
    net.eval()
    semantic = None
    if c.semantic_npz:
        with np.load(c.semantic_npz, allow_pickle=False) as f:
            if f["labels"].tolist() != c.names or f["embeddings"].shape != (
                c.k,
                c.width,
            ):
                raise ValueError(
                    "Provide pooled semantic embeddings in protocol label order [K,D]"
                )
            semantic = torch.as_tensor(
                f["embeddings"], device=c.device, dtype=torch.float32
            )
    # Only training scans are accessed here. Infer on a lower-resolution full
    # CT grid so the teacher sees the entire field of view without a K x CT tensor.
    subs = [s for s, v in m["cases"].items() if v["split"] == "train"]
    for s in tqdm(subs, desc="Training-only teacher features", unit="scan"):
        todo = []
        for i, _ in enumerate(c.angles):
            p = kdpath(c, s, i)
            if (
                not verified(p, p.with_suffix(".json"))
                or read(p.with_suffix(".json"))["teacher"] != parent
            ):
                todo.append(i)
        if not todo:
            continue
        v = volume(c, s)
        hu = torch.tensor(v["hu"], device=c.device)
        lab = torch.tensor(v["labels"], device=c.device).long()
        shape = hu.shape
        small = tuple(
            max(2, round(n * min(1, c.teacher_axis / max(shape)))) for n in shape
        )
        t = F.interpolate(
            hu[None, None], size=small, mode="trilinear", align_corners=False
        )[0, 0]
        a = net.enc(t[None, None] / 1000)
        deep = net.deep(F.avg_pool3d(a, 2, ceil_mode=True))
        f = net.fuse(
            torch.cat(
                (
                    a,
                    F.interpolate(
                        deep, size=small, mode="trilinear", align_corners=False
                    ),
                ),
                1,
            )
        )[0]
        f = F.interpolate(f[None], size=shape, mode="trilinear", align_corners=False)[0]
        mu = attenuation(hu)
        adj = mu.new_zeros(c.k, c.k)
        for axis in range(3):
            n = shape[axis] - 1
            left, right = lab.narrow(axis, 0, n), lab.narrow(axis, 1, n)
            ok = (
                (left != right)
                & (mu.narrow(axis, 0, n) > 1e-5)
                & (mu.narrow(axis, 1, n) > 1e-5)
            )
            ab = torch.bincount(left[ok] * c.k + right[ok], minlength=c.k**2).reshape(
                c.k, c.k
            )
            adj += ab + ab.T
        tokens = f.new_zeros(c.k, c.width)
        for j in range(0, lab.numel(), 65536):
            sl = slice(j, j + 65536)
            tokens.index_add_(0, lab.flatten()[sl], f.flatten(1).T[sl])
        tokens = (
            tokens / torch.bincount(lab.flatten(), minlength=c.k).clamp_min(1)[:, None]
        )
        tokens = torch.einsum("kde,ke->kd", net.head.adapter, tokens)
        if semantic is not None:
            tokens = F.normalize(tokens, dim=-1) + F.normalize(semantic, dim=-1)
        cc = copy.copy(c)
        cc.size = c.size // 4
        cc.chunk = min(c.chunk, 128)
        z, y, x = shape
        sp = v["spacing"]
        xx = (torch.arange(x, device=c.device) + 0.5 - 0.5 * x) * float(sp[0])
        yy = (torch.arange(y, device=c.device) + 0.5 - 0.5 * y) * float(sp[1])
        for i in todo:
            theta = np.deg2rad(c.angles[i])
            depth = (
                xx * float(np.sin(theta)) + yy[:, None] * float(np.cos(theta))
            ) / float(np.linalg.norm(np.array([x, y, z]) * sp) * 0.5)
            attrs = torch.cat([f, depth.expand(1, z, y, x)])
            mass, weighted = sparse_project(mu, lab, sp, c.angles[i], cc, attrs)
            k, r, col = (mass > c.min_ray).nonzero(as_tuple=True)
            values = weighted[k, :, r, col] / mass[k, r, col, None]
            # Linear W commutes with summation. Apply it after sparse accumulation.
            target = torch.bmm(net.head.adapter[k], values[:, :-1, None]).squeeze(-1)
            if not torch.isfinite(target).all():
                raise FloatingPointError("Teacher cache diverged")
            invalidate(c, kdpath(c, s, i))
            commit_npz(
                kdpath(c, s, i),
                {"teacher": parent, "support": len(k), "angle": c.angles[i]},
                indices=torch.stack([k, r, col]).int().cpu().numpy(),
                features=target.half().cpu().numpy(),
                depth=values[:, -1].half().cpu().numpy(),
                mass=mass[k, r, col].cpu().numpy(),
                contact=(adj > 0).cpu().numpy(),
                tokens=tokens.half().cpu().numpy(),
            )
    atomic_json(c.data / "teacher_ready.json", {"teacher": parent, "data": m["id"]})


def load_training_view(c, rec, kd):
    row = getview(c, rec)
    if kd:
        p = kdpath(c, *rec[:2])
        with np.load(localfile(c, p), allow_pickle=False) as a:
            side = c.size // 4
            ids = tuple(a["indices"])
            ray = np.zeros((c.k, side, side, c.width), dtype="float32")
            mass = np.zeros((c.k, side, side), dtype="float32")
            depth = np.zeros_like(mass)
            ray[ids] = a["features"]
            mass[ids] = a["mass"]
            depth[ids] = a["depth"]
            row.update(
                ray=torch.from_numpy(ray),
                mass=torch.from_numpy(mass),
                depth=torch.from_numpy(depth),
                tokens=torch.from_numpy(a["tokens"].astype("float32")),
                contact=torch.from_numpy(a["contact"].astype("float32")),
            )
    return row


def score_vector(pred, b):
    if not torch.isfinite(pred).all():
        raise FloatingPointError("Nonfinite predicted layer")
    mask = b["y"][:, :-1] > 1e-4
    valid = b["valid"][:, :-1] & mask.any((-1, -2))
    e = (pred[:, :-1] - b["y"][:, :-1]).abs()
    reg = (e * mask).sum((-1, -2)) / mask.sum((-1, -2)).clamp_min(1)
    return reg[valid].mean().item() if valid.any() else None


@torch.no_grad()
def validate(c, stage, model, student=None):
    model.eval()
    m = manifest(c)
    values = defaultdict(list)
    if stage == "teacher":
        for s, v in m["cases"].items():
            if v["split"] == "val" and not v["calibration"]:
                b = batch([ct_patch(c, s, 0)], c.device)
                logits, _ = model(b["x"])
                values[v["group"]].append(
                    float(teacher_loss(logits, b["lab"], b["valid"]))
                )
    else:
        for rec in tqdm(records(c, "val"), desc="Validation", leave=False):
            b = batch([getview(c, rec)], c.device)
            if stage in PARENTS:
                o = student(b["x"])
                pred, _ = model.sample(b["x"], o, sample_seed(c, rec))
            else:
                pred = model(b["x"])["layers"]
            value = score_vector(pred, b)
            if value is not None:
                values[m["cases"][rec[0]]["group"]].append(value)
    if not values:
        raise ValueError("No train-supported positive validation labels")
    score = float(np.mean([np.mean(x) for x in values.values()]))
    if not np.isfinite(score):
        raise FloatingPointError("Invalid validation score")
    return score


class MultiJournal(Journal):
    """Use upstream RNG and cursor snapshots. Optionally retain every step forever."""

    archive = False

    def save(self, epoch_end=False):
        super().save(epoch_end)
        if self.archive and not epoch_end:
            dst = self.folder / f"step_{self.state['step']:09d}.pt"
            tmp = dst.with_suffix(".part")
            shutil.copyfile(self.folder / "latest.pt", tmp)
            os.replace(tmp, dst)


def export_best(c, j, name):
    hist = j.state["history"]
    if not hist:
        return
    row = min(hist, key=lambda x: x["validation"])
    path = best_path(c, name)
    if path.exists():
        try:
            old = load_weights(c, name)
            if old["epoch"] == row["epoch"] and old["score"] == row["validation"]:
                return
        except Exception:
            pass
    epoch = j.folder / f"epoch_{row['epoch']:04d}.pt"
    if (
        not epoch.exists()
        and row["epoch"] == j.state["epoch"]
        and j.state["batch"] == 0
    ):
        j.save(epoch_end=True)
    ck = torch.load(epoch, map_location="cpu", weights_only=True)
    atomic_save(
        path,
        dict(
            stage=name,
            version=c.version,
            data_id=j.config["data_id"],
            revisions=j.config["revisions"],
            parent=j.config["parent"],
            epoch=row["epoch"],
            score=row["validation"],
            model=ck["models"]["net"],
        ),
    )


def train(c, stage, variant="full", stop_after=None):
    set_seed(c.seed)
    m = manifest(c)
    parent = None
    name = variant if stage == "student" else stage
    student = disc = None
    perceptual = None
    epochs = c.diffusion_epochs if stage in PARENTS else getattr(c, stage + "_epochs")
    if stage == "teacher":
        model = teacher_model(c).to(c.device)
        data = [
            (s, j)
            for s, v in m["cases"].items()
            if v["split"] == "train"
            for j in range(c.patches)
        ]
    else:
        if read(c.data / "rendered.json")["id"] != m["id"]:
            raise ValueError("Incomplete projection cache")
        data = records(c, "train")
        if stage == "student":
            model = make_student(c, variant)
            if model.use_kd:
                parent = sha(best_path(c, "teacher"))
                if read(c.data / "teacher_ready.json") != {
                    "teacher": parent,
                    "data": m["id"],
                }:
                    raise ValueError("Rebuild teacher cache")
            if model.codec is not None:
                disc = PatchDiscriminator(c=16).to(c.device)
                if c.perceptual == "lpips":
                    perceptual = Perceptual("lpips").to(c.device)
        elif stage in PARENTS:
            parent = sha(best_path(c, PARENTS[stage]))
            student = load_student(c, PARENTS[stage])
            model = (
                ResidualDiffusion(c, m["enabled"])
                if stage == "diffusion"
                else LatentDDPM(c, student.codec)
            ).to(c.device)
        else:
            raise ValueError(stage)
    models = {"net": model}
    params = [p for p in model.parameters() if p.requires_grad]
    optim = {"net": torch.optim.AdamW(params, lr=c.lr)}
    if disc is not None:
        models["discriminator"] = disc
        optim["discriminator"] = torch.optim.AdamW(
            disc.parameters(), lr=c.lr, betas=(0.5, 0.9)
        )
    config = {
        "data_id": m["id"],
        "version": c.version,
        "parent": parent,
        "revisions": getattr(model, "revisions", {}),
        "name": name,
        "method": asdict(model.opt) if stage == "student" else stage,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in params),
    }
    j = MultiJournal(
        c.ck / name, config, models, optim, c.device, save_steps=c.save_steps
    )
    j.archive = c.archive_steps
    # Remove uncommitted lines following a rollback to previous.pt.
    path = j.folder / "steps.jsonl"
    if path.exists():
        import json

        latest = {}
        for row in path.read_text().splitlines():
            try:
                n = json.loads(row)["step"]
            except (ValueError, KeyError):
                continue
            if n <= j.state["step"]:
                latest[n] = row
        new = path.with_suffix(".tmp")
        new.write_text("".join(latest[n] + "\n" for n in sorted(latest)))
        os.replace(new, path)
    export_best(c, j, name)
    print(
        f"{name}: {len(data)} samples per epoch, {config['trainable']:,} trainable parameters",
        flush=True,
    )
    state = j.state
    while state["epoch"] < epochs:
        epoch = state["epoch"]
        model.train()
        if disc is not None:
            disc.train()
        order = batch_indices(len(data), c.batch, c.seed, epoch)
        if state["batch"] > len(order):
            raise RuntimeError("Cursor out of range")
        with tqdm(
            total=len(order),
            initial=state["batch"],
            desc=f"{name} {epoch + 1}/{epochs}",
            unit="batch",
        ) as bar:
            for indices in order[state["batch"] :]:
                start = time.perf_counter()
                optim["net"].zero_grad(set_to_none=True)
                if stage == "teacher":
                    b = batch(
                        [
                            ct_patch(c, data[i][0], data[i][1] + epoch * c.patches)
                            for i in indices
                        ],
                        c.device,
                    )
                    pred, _ = model(b["x"])
                    loss = teacher_loss(pred, b["lab"], b["valid"])
                    logs = {}
                elif stage == "student":
                    b = batch(
                        [load_training_view(c, data[i], model.use_kd) for i in indices],
                        c.device,
                    )
                    progress = (epoch + 1) / epochs
                    o = model(b["x"], progress=progress)
                    pair = (
                        batch(
                            [paired_view(c, data[i], epoch) for i in indices], c.device
                        )
                        if model.opt.multiview
                        and (progress > 0.65 or not model.opt.stage)
                        else None
                    )
                    loss, logs = student_loss(
                        c, model, o, b, progress, pair, perceptual
                    )
                    if disc is not None:
                        g, d = adversarial(disc, o, b, optim["discriminator"])
                        loss = loss + 0.01 * g
                        logs.update(generator=g, discriminator=d)
                else:
                    b = batch([getview(c, data[i]) for i in indices], c.device)
                    with torch.no_grad():
                        o = student(b["x"])
                    loss = model.loss(o, b)
                    logs = {
                        (
                            "velocity_mse" if stage == "diffusion" else "epsilon_mse"
                        ): loss
                    }
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{name} nonfinite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optim["net"].step()
                if c.device.startswith("cuda"):
                    torch.cuda.synchronize()
                    logs["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
                logs["step_seconds"] = time.perf_counter() - start
                j.batch_done({"loss": loss, **logs})
                bar.update()
                bar.set_postfix(loss=f"{loss.detach().item():.4f}", refresh=False)
                if stop_after and state["step"] >= stop_after:
                    if state["step"] % c.save_steps:
                        j.save()
                    print("Planned interruption after durable step", state["step"])
                    return
        score = validate(c, stage, model, student)
        j.finish_epoch({"validation": score})
        export_best(c, j, name)
    print("Best checkpoint", best_path(c, name), flush=True)
