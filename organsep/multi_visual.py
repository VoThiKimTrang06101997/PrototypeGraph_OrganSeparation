"""Single-projection inference and publication-oriented diagnostic panels."""

from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

from .checkpoint import atomic_json
from .multi_auxiliary import user_prompts
from .multi_config import csvout, digest, read, sha
from .multi_data import getview, manifest, records, save_npz
from .multi_eval import locked, model_signature
from .multi_train import best_path, load_diffusion, load_student, sample_seed


def grid(n, head, title, note):
    fig, axes = plt.subplots(
        n, len(head), figsize=(2.23 * len(head) + 2.15, 2.18 * n + 1.16), squeeze=False
    )
    fig.subplots_adjust(
        left=1.95 / fig.get_figwidth(),
        right=0.985,
        bottom=0.44 / fig.get_figheight(),
        top=1 - 0.88 / fig.get_figheight(),
        wspace=0.055,
        hspace=0.08,
    )
    fig.text(
        0.024,
        1 - 0.24 / fig.get_figheight(),
        title,
        fontsize=15,
        weight="bold",
        color="#152F42",
        va="center",
    )
    fig.text(
        0.024,
        0.17 / fig.get_figheight(),
        note,
        color="#466475",
        fontsize=9,
        va="center",
    )
    for ax, name in zip(axes[0], head):
        ax.set_title(name, fontsize=10, color="#126766", weight="bold", pad=7)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("#0D2030")
        for spine in ax.spines.values():
            spine.set_visible(False)
    return fig, axes


def label(ax, name):
    words = name.replace("_", " ").split()
    if len(" ".join(words)) > 20:
        text = (
            " ".join(words[: len(words) // 2])
            + "\n"
            + " ".join(words[len(words) // 2 :])
        )
    else:
        text = " ".join(words)
    ax.set_ylabel(
        text.title(),
        rotation=0,
        ha="right",
        va="center",
        fontsize=9,
        labelpad=9,
        color="#203E52",
        weight="bold",
    )


def finish(fig, path):
    fig.savefig(path, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def image(ax, a, vmax=1, cmap="gray"):
    ax.imshow(a, cmap=cmap, vmin=0, vmax=max(vmax, 1e-7), interpolation="nearest")


def overlay(ax, x, heat, limit):
    image(ax, x)
    h = np.clip(heat / max(limit, 1e-7), 0, 1)
    ax.imshow(
        h, vmin=0, vmax=1, cmap="turbo", alpha=0.12 + 0.67 * h, interpolation="bilinear"
    )


def unavailable(ax, text):
    ax.text(
        0.5,
        0.5,
        text,
        ha="center",
        va="center",
        transform=ax.transAxes,
        color="white",
        fontsize=9,
    )


def plot_layers(
    path, names, indices, x, base, ref, target, valid, enabled, attention, title
):
    heads = [
        "Input",
        "Reference",
        "Student",
        "Refinement",
        "Student error",
        "Spatial weight",
    ]
    fig, axes = grid(
        len(indices),
        heads,
        title,
        "Linear attenuation per row · shared reference/prediction scale · absolute error in magma · spatial weight up to 4× uniform",
    )
    for row, j in zip(axes, indices):
        label(row[0], names[j])
        image(row[0], x)
        ok = target is not None and valid[j]
        scale = max(
            float(base[j].max()),
            float(ref[j].max()),
            float(target[j].max()) if ok else 0,
            1e-5,
        )
        if ok:
            image(row[1], target[j], scale)
            image(row[4], abs(base[j] - target[j]), scale, "magma")
        else:
            unavailable(row[1], "No scored target")
            unavailable(row[4], "Unavailable")
        if enabled[j]:
            image(row[2], base[j], scale)
            image(row[3], ref[j], scale)
            overlay(row[5], x, attention[j], 4.0)
        else:
            for col in (2, 3, 5):
                unavailable(row[col], "No training support")
    finish(fig, path)


@torch.inference_mode()
def infer(c, split="val", index=0, input_file=None, prompt_path=None):
    choice = locked(c)
    net = load_student(c)
    den = load_diffusion(c)
    enabled = np.array(manifest(c)["enabled"])
    target = valid = None
    if input_file:
        path = Path(input_file)
        with np.load(path, allow_pickle=False) as f:
            x = np.array(f["mixed"], dtype=np.float32)
        if x.shape == (1, c.size, c.size):
            x = x[0]
        if x.shape != (c.size, c.size) or not np.isfinite(x).all() or x.min() < 0:
            raise ValueError(
                "Expected one calibrated finite, nonnegative mixed image at configured resolution"
            )
        rec = ("external_" + sha(path)[:12], 0, None)
        x = torch.from_numpy(x)[None]
    else:
        rec = records(c, split)[index]
        b = getview(c, rec)
        x = b["x"]
        target = b["y"].numpy()
        valid = b["valid"].numpy()
    seed = sample_seed(c, rec)
    title = f"{rec[0]}  ·  " + (
        f"{rec[2]}°" if rec[2] is not None else "external projection"
    )
    folder = c.report / "inference" / f"{rec[0]}_view{rec[1]:03d}"
    x = x[None].to(c.device)
    details = read(prompt_path) if prompt_path else {}
    if details:
        folder = folder.with_name(folder.name + "_interactive_" + digest(details)[:10])
    folder.mkdir(parents=True, exist_ok=True)
    hint, absent = user_prompts(c, details, x)
    o = net(x, hint, absent)
    lat, latframes = None, {}
    if c.latent:
        latent = load_diffusion(c, "latent", net)
        lat, latframes = latent.sample(x, o, seed, trace=True)
    ref, frames = den.sample(x, o, seed, trace=True)

    def arr(t):
        return t.detach().cpu().float().numpy()

    def full(t):
        return arr(
            F.interpolate(t, size=x.shape[-2:], mode="bilinear", align_corners=False)
        )[0]

    pupil = arr(o["layers"])[0]
    refine = arr(ref)[0]
    chosen = {
        "full": pupil,
        "diffusion": refine,
        "latent": arr(lat)[0] if lat is not None else None,
    }[choice]
    gray = arr(torch.log1p(x))[0, 0]
    gray = gray / max(gray.max(), 1e-7)
    a = o["attention"]
    spatial = full(a) * (a.shape[-2] * a.shape[-1])
    sim = full(o["text"]) if "text" in o else None
    ids = o["ids"][0].cpu().numpy()
    used = [int(np.unique(v).size) for v in ids]
    codes = arr(o["recon"])[0]
    current = arr(o["coarse"])[0]
    part = arr(o["part"])[0]
    graph = arr(o["graph"])[0]
    out = {
        "mixed": arr(x)[0],
        "labels": np.asarray(c.names),
        "enabled": enabled,
        "student": pupil,
        "diffusion": refine,
        "selected": chosen,
        "graph": graph,
        "prototype_assignments": part,
        "parent_part_vectors": arr(o["bank"]),
        "spatial_weight": spatial,
        "vq_input": current,
        "vq_recon": codes,
        "vq_ids": ids,
        "frequency_gates": arr(o["gates"])[0],
        "student_support": arr(o["support"].sigmoid())[0],
        "student_gaussian_sd": arr(o["log_scale"].exp())[0],
        "null_probability": arr(o["null"])[0],
        "predicted_depth": arr(o["depth"])[0],
        "predicted_contact": arr(o["contact"].sigmoid())[0],
        "known_absent": arr(absent)[0],
    }
    if lat is not None:
        out["latent"] = arr(lat)[0]
    fitpath = c.report / "calibration" / choice / "fit.json"
    if fitpath.exists() and not details:
        fit = read(fitpath)
        if fit["identity"] != model_signature(c, choice):
            raise RuntimeError("Recalibrate changed checkpoint")
        sd = (
            out["student_gaussian_sd"]
            * np.array(fit["scale"], np.float32)[:, None, None]
        )
        out.update(
            calibrated_sd=sd,
            abstain=(sd > fit["threshold"]) | ~np.asarray(fit["fitted"])[:, None, None],
            lower95=np.maximum(chosen - 1.96 * sd, 0),
            upper95=np.minimum(chosen + 1.96 * sd, out["mixed"]),
        )
    if target is not None:
        out.update(target=target, valid=valid)
    if sim is not None:
        out["text_cosine"] = sim
    if not np.isfinite(chosen).all() or np.min(chosen) < -1e-6:
        raise FloatingPointError("Invalid prediction")
    save_npz(folder / "inference.npz", **out)
    steps = {n: arr(ft)[0] for n, ft in frames.items()}
    save_npz(
        folder / "trajectory.npz", **{f"step_{n:03d}": v for n, v in steps.items()}
    )
    selected = [
        c.names.index(n)
        for n in c.preview_labels
        if n in c.names and enabled[c.names.index(n)]
    ]
    if not selected:
        selected = np.nonzero(enabled)[0][:6].tolist()
    selected = selected[:10]
    plot_layers(
        folder / "01_summary.png",
        c.names,
        selected,
        gray,
        pupil,
        refine,
        target,
        valid,
        enabled,
        spatial,
        "Source layers  /  " + title + "  ·  selected " + choice,
    )
    heads = (
        ["Input"]
        + (["CLIP prompt"] if sim is not None else [])
        + ["Organ weight"]
        + [f"P{j + 1}" for j in range(c.parts)]
        + ["Student"]
    )
    fig, ax = grid(
        len(selected),
        heads,
        "Organ and part prototypes  /  " + title,
        "Warm colors show larger weights · Part maps show local assignments × pooled organ weight · CLIP scores, when shown, are relative",
    )
    for row, j in zip(ax, selected):
        label(row[0], c.names[j])
        image(row[0], gray)
        start = 1
        if sim is not None:
            heat = sim[j] - sim[j].min()
            overlay(row[1], gray, heat, heat.max())
            start += 1
        overlay(row[start], gray, spatial[j], 4)
        probs = full(o["part"][:, j])
        for l in range(c.parts):
            overlay(row[start + 1 + l], gray, probs[l] * spatial[j], 2.0)
        image(row[-1], pupil[j], pupil[j].max())
    finish(fig, folder / "02_prototypes.png")
    fig, ax = grid(
        len(selected),
        ["Fraction", "VQ reconstruction", "Absolute error", "Code index"],
        "Organ-specific VQGAN  /  " + title,
        "Coarse source fractions and error use [0, 1] · code colors are discrete IDs · each organ has its own dictionary",
    )
    for row, j in zip(ax, selected):
        label(row[0], c.names[j])
        image(row[0], current[j])
        image(row[1], codes[j])
        image(row[2], np.abs(codes[j] - current[j]), 1, "magma")
        image(row[3], ids[j], c.codes - 1, "turbo")
        row[3].text(
            0.04,
            0.04,
            f"{used[j]} / {c.codes} codes",
            transform=row[3].transAxes,
            color="white",
            fontsize=8,
            bbox={"facecolor": "black", "alpha": 0.7, "pad": 2},
        )
    finish(fig, folder / "03_vqgan.png")
    fig, ax = grid(
        len(selected),
        ["Student"] + [f"Step {n}" for n in steps] + ["Reference"],
        "Uncertainty-guided DDIM  /  " + title,
        "Each step shows the estimated clean, bounded correction · same linear scale within a row · reference excluded from model input",
    )
    for row, j in zip(ax, selected):
        label(row[0], c.names[j])
        ys = [pupil[j]] + [a0[j] for a0 in steps.values()]
        if target is not None and valid[j]:
            ys.append(target[j])
        else:
            unavailable(row[-1], "No scored target")
        mx = max(float(v.max()) for v in ys)
        for a0, v in zip(row, ys):
            image(a0, v, mx)
    finish(fig, folder / "04_diffusion.png")
    if latframes:
        steps2 = {n: arr(frame)[0] for n, frame in latframes.items()}
        save_npz(
            folder / "latent_trajectory.npz",
            **{f"step_{n:03d}": v for n, v in steps2.items()},
        )
        fig, ax = grid(
            len(selected),
            ["Student"] + [f"Step {n}" for n in steps2] + ["Selected"],
            "Conditional latent diffusion  /  " + title,
            "Denoised VQ latents decoded and projected to a nonnegative mixture · shared scale per row",
        )
        for row, j in zip(ax, selected):
            label(row[0], c.names[j])
            imgs = [pupil[j]] + [a0[j] for a0 in steps2.values()] + [chosen[j]]
            for cell, img in zip(row, imgs):
                image(cell, img, max(m.max() for m in imgs))
        finish(fig, folder / "05_latent.png")
    fig, ax = grid(
        len(selected),
        ["LL", "LH", "HL", "HH", "Support", "Layer SD", "Selected"],
        "Frequency gates and reliability  /  " + title,
        "Gates and support use [0, 1] · cyan contour at 0.5 support · "
        + ("validation-scaled SD" if "calibrated_sd" in out else "raw student SD"),
    )
    for row, j in zip(ax, selected):
        label(row[0], c.names[j])
        for cell, band in zip(row, out["frequency_gates"][j]):
            image(cell, band, 1, "viridis")
        image(row[4], gray)
        prob = out["student_support"][j]
        if prob.min() < 0.5 < prob.max():
            row[4].contour(prob, levels=[0.5], colors=["#40f1df"], linewidths=1)
        sd = out.get("calibrated_sd", out["student_gaussian_sd"])[j]
        image(row[5], sd, sd.max(), "magma")
        image(row[6], chosen[j], chosen[j].max())
    finish(fig, folder / "06_frequency_reliability.png")
    csvout(
        folder / "code_usage.csv",
        [
            dict(label=n, enabled=bool(enabled[i]), used=used[i], capacity=c.codes)
            for i, n in enumerate(c.names)
        ],
    )
    csvout(
        folder / "graph.csv",
        [
            {"source": n, **dict(zip(c.names, graph[i].tolist()))}
            for i, n in enumerate(c.names)
        ],
    )
    pages = folder / "all_layers"
    pages.mkdir(exist_ok=True)
    for start in tqdm(range(0, c.k, 8), desc="Render all structures", unit="page"):
        chunk = range(start, min(c.k, start + 8))
        plot_layers(
            pages / f"layers_{start + 1:03d}_{chunk.stop:03d}.png",
            c.names,
            chunk,
            gray,
            pupil,
            refine,
            target,
            valid,
            enabled,
            spatial,
            f"Layers {start + 1}–{chunk.stop}  /  " + title,
        )
    meta = {
        "path": str(folder),
        "choice": choice,
        "seed": seed,
        "prompt": details,
        "calibrated": "calibrated_sd" in out,
        "latent_sha": sha(best_path(c, "latent")) if c.latent else None,
        "source": list(rec),
        "student_sha": sha(best_path(c, "full")),
        "diffusion_sha": sha(best_path(c, "diffusion")),
        "steps": list(steps),
        "conservation": float(np.abs(chosen.sum(0) - out["mixed"][0]).max()),
    }
    atomic_json(folder / "inference.json", meta)
    atomic_json(c.report / "last_inference.json", meta)
    print("Saved all outputs to", folder)
    return folder
