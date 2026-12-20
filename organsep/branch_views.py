"""Explain the saved inference tensors. Never approximate unseen steps by interpolation."""

import math

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .checkpoint import atomic_json
from .data import save_npz
from .multi_auxiliary import user_prompts
from .multi_config import csvout, digest, read, sha
from .multi_train import best_path, load_diffusion, load_student
from .organ_guide import INK, PAPER, pretty, savefig, trace


def code_stats(grid, capacity):
    grid = np.asarray(grid)
    if (
        not np.issubdtype(grid.dtype, np.integer)
        or grid.size == 0
        or grid.min() < 0
        or grid.max() >= capacity
    ):
        raise ValueError("Code indices do not match the configured dictionary")
    counts = np.bincount(grid.ravel(), minlength=capacity)
    q = counts[counts > 0] / counts.sum()
    return counts, dict(
        active=int(len(q)),
        capacity=int(capacity),
        tokens=int(grid.size),
        perplexity=float(np.exp(-np.sum(q * np.log(q)))),
        top_id=int(counts.argmax()),
        dominant_fraction=float(q.max()),
    )


def axes(n, m, title, caption, w=2.2, h=2.3):
    width = max(10, w * m + 0.72)
    height = n * h + 1.3
    fig, ax = plt.subplots(
        n, m, squeeze=False, figsize=(width, height), facecolor=PAPER
    )
    fig.subplots_adjust(
        left=0.34 / width,
        right=1 - 0.34 / width,
        top=1 - 1.07 / height,
        bottom=0.3 / height,
        hspace=0.31,
        wspace=0.065,
    )
    fig.text(0.34 / width, 1 - 0.36 / height, title, size=16, weight="bold", color=INK)
    fig.text(0.34 / width, 1 - 0.64 / height, caption, size=9.4, color="#415B6E")
    for a in ax.flat:
        a.set_axis_off()
    return fig, ax


def tile(ax, title, a, scale=1, cmap="gray", lo=0):
    ax.set_title(title, color=INK, size=9.4, pad=5, weight="semibold")
    if a is None:
        ax.imshow(np.zeros((2, 2)), cmap="gray", vmin=0, vmax=1)
        ax.text(
            0.5,
            0.5,
            "Unavailable",
            color="white",
            ha="center",
            va="center",
            transform=ax.transAxes,
            size=9,
        )
    else:
        ax.imshow(
            a, interpolation="nearest", vmin=lo, vmax=max(scale, lo + 1e-9), cmap=cmap
        )


def overlay(ax, title, x, heat, limit):
    if heat is None:
        return tile(ax, title, None)
    tile(ax, title, x)
    a = np.clip(heat / max(float(limit), 1e-8), 0, 1)
    ax.imshow(
        a,
        vmin=0,
        vmax=1,
        cmap="turbo",
        alpha=np.clip(a * 0.65 + 0.12, 0, 0.83),
        interpolation="bilinear",
    )


def branch_panel(dst, caption, labels, j, x, d, gt):
    s = d["student"][j]
    lat = d["latent"][j] if "latent" in d else None
    row = [x, gt, s, d["diffusion"][j], lat, d["selected"][j]]
    mx = max(float(v.max()) for v in row[1:] if v is not None)
    fig, axs = axes(
        3,
        6,
        caption + "    /    Source estimates",
        "First row shares one attenuation scale after the input. Errors share a second scale. Frequency gates and support use 0–1.",
    )
    for h, (a, v, name) in enumerate(
        zip(
            axs[0],
            row,
            ["DRR", "Reference", "Student", "Diffusion", "Latent", "Selected"],
        )
    ):
        tile(a, name, v, mx if h else 1)
    p = d["student_support"][j]
    tile(axs[1, 0], "Support", p, 1, "viridis")
    tile(axs[1, 1], "Support at 0.50", x)
    if gt is not None:
        trace(axs[1, 1], gt > 1e-4, "#44efd0")
    trace(axs[1, 1], p >= 0.5, "#ffc054", True)
    errs = [abs(v - gt) if gt is not None and v is not None else None for v in row[2:]]
    top = max([float(v.max()) for v in errs if v is not None] or [1])
    for a, v, t in zip(
        axs[1, 2:],
        errs,
        ["Student error", "Diffusion error", "Latent error", "Selected error"],
    ):
        tile(a, t, v, top, "magma")
    for a, v, band in zip(axs[2], d["frequency_gates"][j], ["LL", "LH", "HL", "HH"]):
        tile(a, band + " gate", v, 1, "viridis")
    key = "calibrated_sd" if "calibrated_sd" in d else "student_gaussian_sd"
    sd = d[key][j]
    tile(
        axs[2, 4],
        "Scaled SD" if key == "calibrated_sd" else "Raw SD",
        sd,
        float(sd.max()),
        "magma",
    )
    tile(
        axs[2, 5],
        "Abstention",
        d["abstain"][j] if "abstain" in d else None,
        1,
        "cividis",
    )
    savefig(fig, dst / "01_branches.png")

    parts = F.interpolate(
        torch.as_tensor(d["prototype_assignments"][j : j + 1]),
        size=x.shape,
        mode="bilinear",
        align_corners=False,
    )[0].numpy()
    spatial = d["spatial_weight"][j]
    columns = max(4, len(parts))
    fig, axs = axes(
        2,
        columns,
        caption + "    /    Prototype attention",
        "Each part uses assignment × spatial weight. Warm colors show larger values. The text map uses its own relative scale.",
        w=2.95,
        h=2.78,
    )
    tile(axs[0, 0], "Input", x)
    sim = d["text_cosine"][j] if "text_cosine" in d else None
    if sim is not None:
        sim = sim - sim.min()
    overlay(
        axs[0, 1], "CLIP prompt", x, sim, float(sim.max()) if sim is not None else 1
    )
    overlay(axs[0, 2], "Organ pooling", x, spatial, 4.0)
    tile(axs[0, 3], "Student", s, float(s.max()))
    for k, v in enumerate(parts):
        overlay(axs[1, k], f"Part {k + 1}", x, v * spatial, 2.0)
    savefig(fig, dst / "02_attention.png")
    neighbors = [
        int(k)
        for k in np.argsort(-d["graph"][j])
        if k != j and d["enabled"][k] and labels[k] != "residual"
    ][:8]
    if neighbors:
        fig, ax = plt.subplots(figsize=(9, 4.4), layout="constrained")
        vals = d["graph"][j, neighbors][::-1]
        ax.barh(range(len(neighbors)), vals, color="#137A7C")
        ax.set_yticks(
            range(len(neighbors)), [pretty(labels[k]) for k in neighbors[::-1]]
        )
        ax.set_xlabel("Learned graph weight")
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.set_title(
            caption + "   /   Strongest graph edges",
            size=13,
            loc="left",
            color=INK,
            pad=14,
        )
        savefig(fig, dst / "06_graph.png")


def vq_panel(dst, caption, d, j, book, capacity):
    ids = d["vq_ids"][j]
    counts, stats = code_stats(ids, capacity)
    source, recon = d["vq_input"][j], d["vq_recon"][j]
    err = abs(recon - source)
    stats["reconstruction_mae"] = float(err.mean())
    csvout(
        dst / "code_counts.csv",
        [
            dict(code_id=i, count=int(v), fraction=float(v / ids.size))
            for i, v in enumerate(counts)
        ],
    )
    fig, axs = axes(
        2,
        4,
        caption + "    /    VQGAN codebook",
        f"{stats['active']} / {capacity} codes used    •    Perplexity {stats['perplexity']:.2f}    •    Most frequent ID {stats['top_id']}    •    Reconstruction MAE {err.mean():.5f}",
        w=3.25,
        h=3.26,
    )
    mx = float(max(source.max(), recon.max()))
    fig.subplots_adjust(left=0.055, bottom=0.105, wspace=0.19)
    tile(axs[0, 0], "Fraction input", source, mx)
    tile(axs[0, 1], "VQ reconstruction", recon, mx)
    tile(axs[0, 2], "Absolute error", err, float(err.max()), "magma")
    tile(axs[0, 3], "Code IDs", ids, max(capacity - 1, 1), "turbo")
    for a in axs[1, :3]:
        a.set_axis_on()
        a.tick_params(axis="both", labelsize=7)
        a.spines[["top", "right"]].set_visible(False)
    hist = axs[1, 0]
    hist.bar(np.arange(capacity), counts, color="#177B7D", width=0.85)
    hist.set_title("Usage by code ID", size=10, color=INK)
    hist.set_xlabel("Code ID", fontsize=8)
    if book is not None:
        v = book[j]
        save_npz(dst / "codebook.npz", vectors=v, indices=ids, counts=counts)
        emb = axs[1, 1]
        bound = float(abs(v).max())
        emb.imshow(
            v.T,
            cmap="RdBu_r",
            aspect="auto",
            vmin=-bound,
            vmax=bound,
            interpolation="nearest",
        )
        emb.set_title("Dictionary vectors", size=10, color=INK)
        emb.set_xlabel("Code ID", fontsize=8)
        norm = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)
        sim = axs[1, 2]
        sim.imshow(
            norm @ norm.T, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest"
        )
        sim.set_title("Code cosine similarity", size=10, color=INK)
        sim.set_xlabel("Code ID", fontsize=8)
    else:
        for a in axs[1, 1:3]:
            a.set_axis_off()
            tile(a, "Matching checkpoint needed", None)
    top = np.argsort(-counts)[:7]
    ax = axs[1, 3]
    ax.text(
        0.07,
        0.89,
        "Most frequent codes",
        transform=ax.transAxes,
        weight="bold",
        color=INK,
    )
    for pos, k in enumerate([k for k in top if counts[k]]):
        ax.text(
            0.09,
            0.76 - pos * 0.105,
            f"ID {k:02}     {counts[k]:4d} blocks      {counts[k] / ids.size:5.1%}",
            transform=ax.transAxes,
            size=9,
            color=INK,
        )
    savefig(fig, dst / "03_vq_codebook.png")
    return stats


def timeline(dst, caption, kind, frames, s, final, gt):
    if final is None:
        return
    items = (
        [("Student", s)]
        + [(f"Step {t}", v) for t, v in frames]
        + [("Final", final), ("Reference", gt)]
    )
    n = len(items)
    m = n if n <= 6 else min(6, math.ceil(n / math.ceil(n / 6)))
    mx = max(float(v.max()) for _, v in items if v is not None)
    fig, axs = axes(
        math.ceil(n / m),
        m,
        caption
        + "    /    "
        + ("Latent diffusion" if kind == "latent" else "Residual diffusion"),
        f"{len(frames)} saved reverse steps. Clean estimates share the same linear scale. Final is the branch output, independent of model selection.",
        w=2.52,
        h=2.47,
    )
    for ax, (name, arr) in zip(axs.flat, items):
        tile(ax, name, arr, mx)
    savefig(fig, dst / ("05_latent.png" if kind == "latent" else "04_diffusion.png"))
    if frames:
        csvout(
            dst / (kind + "_steps.csv"),
            [
                dict(
                    step=t,
                    mae_to_student=float(abs(v - s).mean()),
                    mae_to_final=float(abs(v - final).mean()),
                    fg_mae=float(abs(v - gt)[gt > 1e-4].mean())
                    if gt is not None and (gt > 1e-4).any()
                    else None,
                )
                for t, v in frames
            ],
        )


@torch.inference_mode()
def capture(c, meta, mix, ids):
    """Replay the recorded seed. Hooks decode every model call and leave the sampler unchanged."""
    for name, field in [
        ("full", "student_sha"),
        ("diffusion", "diffusion_sha"),
        ("latent", "latent_sha"),
    ]:
        if name == "latent" and not meta.get(field):
            continue
        if sha(best_path(c, name)) != meta[field]:
            raise ValueError(f"Wrong checkpoint for {name}")
    x = torch.from_numpy(mix)[None].to(c.device)
    net = load_student(c)
    hint, absent = user_prompts(c, meta.get("prompt", {}), x)
    o = net(x, hint, absent)
    steps = {}
    for kind in ["diffusion", "latent"]:
        if kind == "latent" and not meta.get("latent_sha"):
            continue
        den = load_diffusion(c, kind, net)
        store = []

        def observe(module, args, pred):
            z = args[0]
            a = module.ab[args[1 if kind == "latent" else 2][0]]
            if kind == "latent":
                clean = ((z - (1 - a).sqrt() * pred) / a.sqrt()).clamp(-3, 3)
                decoded = module.decode(clean, x, o)
            else:
                delta = (a.sqrt() * z - (1 - a).sqrt() * pred).clamp(-1, 1)
                sigma = o["log_scale"].exp() / x.clamp_min(0.01)
                gate = sigma / (sigma + 0.08)
                base = o["frac"]
                delta = F.interpolate(
                    delta, size=x.shape[-2:], mode="bilinear", align_corners=False
                )
                raw = (base + gate * delta).clamp_min(0) * o["alive"][:, :, None, None]
                mass = raw.sum(1, keepdim=True)
                frac = torch.where(mass > 1e-7, raw / mass.clamp_min(1e-7), base)
                decoded = torch.lerp(base, frac, module.mix) * x
            store.append((len(store) + 1, decoded[0, ids].float().cpu().numpy()))

        handle = den.register_forward_hook(observe)
        try:
            final, _ = den.sample(x, o, meta["seed"])
        finally:
            handle.remove()
        if len(store) != den.reverse or not np.allclose(
            store[-1][1], final[0, ids].cpu().numpy(), atol=1e-5
        ):
            raise ValueError(
                "The recorded sampler changed. Do not use mismatched trajectories."
            )
        steps[kind] = store
    return steps


def report(run, folder, root, requested, all_labels=False, c=None):
    meta = read(folder / "inference.json")
    spec = read(run / "protocol.json")
    names = spec["names"]
    path = folder / "inference.npz"
    with np.load(path, allow_pickle=False) as f:
        if f["labels"].tolist() != names:
            raise ValueError("Label order mismatch")
        keys = [
            "mixed",
            "student",
            "enabled",
            "selected",
            "diffusion",
            "latent",
            "graph",
            "frequency_gates",
            "prototype_assignments",
            "spatial_weight",
            "student_support",
            "vq_input",
            "vq_recon",
            "vq_ids",
            "target",
            "valid",
            "text_cosine",
            "abstain",
            "calibrated_sd",
            "student_gaussian_sd",
        ]
        d = {key: f[key] for key in keys if key in f}
    if all_labels:
        ids = np.flatnonzero(d["enabled"]).tolist()
    else:
        if not requested:
            requested = ["heart"] if "heart" in names else [names[0]]
        if set(requested) - set(names):
            raise ValueError("Use exact channel names from the manifest")
        ids = [
            names.index(q)
            for q in dict.fromkeys(requested)
            if d["enabled"][names.index(q)]
        ]
    if not ids:
        raise ValueError("No selected label has a trained channel")
    if c is not None and len(ids) > 8:
        raise ValueError(
            "Full-step replay holds frames in memory. Select up to eight labels per replay."
        )
    print("Inspection channels", len(ids))
    x = np.log1p(d["mixed"][0])
    x /= max(float(x.max()), 1e-8)
    cp = run / "checkpoints" / "full" / "best.pt"
    book = None
    if cp.exists() and sha(cp) == meta["student_sha"]:
        state = torch.load(cp, map_location="cpu", weights_only=True)["model"]
        if "codec.book" in state:
            book = state["codec.book"].float().numpy()
        del state
    if book is None:
        print(
            "No matching codec.book. Showing ID counts without the learned vector matrix."
        )
    traj = {
        "diffusion": folder / "trajectory.npz",
        "latent": folder / "latent_trajectory.npz",
    }
    sig = digest(
        [
            sha(__file__),
            sha(path),
            meta["student_sha"],
            book is not None,
            [(k, sha(v)) for k, v in traj.items() if v.is_file()],
            c is not None,
        ]
    )[:12]
    base = root / "branches" / folder.name / sig
    capacity = int(spec["codes"])
    counts = []
    for j, name in enumerate(names):
        r = code_stats(d["vq_ids"][j], capacity)[1] if d["enabled"][j] else {}
        counts.append(dict(label=name, enabled=bool(d["enabled"][j]), **r))
    csvout(
        base / "code_usage.csv",
        counts,
        fields=[
            "label",
            "enabled",
            "active",
            "capacity",
            "tokens",
            "perplexity",
            "top_id",
            "dominant_fraction",
        ],
    )
    steps = {}
    if c is not None:
        steps = capture(c, meta, d["mixed"], ids)
        for k, frames in steps.items():
            if not np.allclose(frames[-1][1], d[k][ids], rtol=1e-3, atol=0.0002):
                raise ValueError(
                    "Replay and saved inference differ. Run predict with the matching runtime before replay."
                )
    else:
        for kind, p in traj.items():
            if p.is_file() and kind in d:
                with np.load(p, allow_pickle=False) as f:
                    steps[kind] = [
                        (int(k.split("_")[-1]), f[k][ids])
                        for k in sorted(f.files)
                        if k.startswith("step_")
                    ]
                if steps[kind] and not np.allclose(
                    steps[kind][-1][1], d[kind][ids], rtol=1e-4, atol=1e-5
                ):
                    raise ValueError(
                        f"Stale {kind} trajectory. Recreate this prediction."
                    )
    output = []
    for slot, j in enumerate(tqdm(ids, desc="Detailed inference", unit="organ")):
        name = names[j]
        dst = base / name
        caption = meta["source"][0] + "    /    " + pretty(name)
        marker = dst / "complete.json"
        valid = "target" in d and bool(d["valid"][j])
        gt = d["target"][j] if valid else None
        if not marker.exists() or not all(
            (dst / p).exists() for p in read(marker)["figures"]
        ):
            branch_panel(dst, caption, names, j, x, d, gt)
            stat = vq_panel(dst, caption, d, j, book, capacity)
            for kind in ("diffusion", "latent"):
                if kind in d:
                    frames = [(t, v[slot]) for t, v in steps.get(kind, [])]
                    timeline(
                        dst, caption, kind, frames, d["student"][j], d[kind][j], gt
                    )
                    if c is not None:
                        save_npz(
                            dst / (kind + "_all_steps.npz"),
                            **{f"step_{t:03d}": v for t, v in frames},
                        )
            atomic_json(
                marker,
                dict(
                    label=name,
                    reference=valid,
                    code_stats=stat,
                    figures=sorted(q.name for q in dst.glob("*.png")),
                ),
            )
        output.append(str(dst))
    atomic_json(
        root / "last_branches.json",
        dict(
            paths=output,
            folder=str(base),
            source=meta["source"],
            book=book is not None,
            selected=meta["choice"],
            steps={n: [t for t, _ in frames] for n, frames in steps.items()},
        ),
    )
    print("Branch outputs", base)
