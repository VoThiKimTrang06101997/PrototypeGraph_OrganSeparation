"""Group-balanced validation, locked model selection and held-out analysis."""

import csv
import os
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .checkpoint import atomic_json
from .extensions import display
from .multi_config import LOBES, csvout, digest, read, sha
from .multi_data import getview, manifest, records
from .multi_latent import PARENTS
from .multi_train import batch, best_path, load_diffusion, load_student, sample_seed


def mean(items):
    xs = [v for v in items if v is not None]
    return float(np.mean(xs)) if xs else None


def summarize(rows, keys):
    return {k: mean(r[k] for r in rows) for k in keys}


def ci(vals, c):
    a = np.array([v for v in vals if v is not None], dtype=float)
    if len(a) < 2:
        return [None, None]
    rng = np.random.default_rng(c.seed)
    samples = rng.choice(a, size=(c.bootstrap, len(a)), replace=True).mean(axis=1)
    return np.quantile(samples, [0.025, 0.975]).tolist()


def masked(e, m):
    n = m.sum((-1, -2))
    return torch.where(n > 0, (e * m).sum((-1, -2)) / n.clamp_min(1), torch.nan)


def ssim(x, y):
    """Local SSIM, 7x7 uniformly weighted windows, population moments."""

    def pool(z):
        return F.avg_pool2d(z, 7, 1)

    a, b = pool(x), pool(y)
    var = (pool(x * x) - a * a).clamp_min(0) + (pool(y * y) - b * b).clamp_min(0)
    cov = pool(x * y) - a * b
    return (
        ((2 * a * b + 0.01**2) * (2 * cov + 0.03**2))
        / ((a * a + b * b + 0.01**2) * (var + 0.03**2))
    ).mean((-2, -1))


@torch.no_grad()
def view_metrics(c, b, o, pred, refined, opt=None):
    gt = b["y"][0]
    x = b["x"][0]
    y = pred[0]
    valid = b["valid"][0]
    if not torch.isfinite(y).all() or (
        y.min() < -1e-6 and (opt is None or opt.decoder != "direct")
    ):
        raise ValueError("Invalid layer values")
    error = (y - gt).abs()
    support = gt > 1e-4
    multi = (support[:-1] & valid[:-1, None, None]).sum(0)
    named = support[:-1] & valid[:-1, None, None]
    data = {
        "mae": error.mean((-1, -2)),
        "rmse": error.square().mean((-1, -2)).sqrt(),
        "fg_mae": masked(error, support),
        "overlap_fg_mae": masked(error, support & (multi >= 2)),
        "fraction_mae": masked(error / x.clamp_min(1e-6), x > 1e-4),
    }
    halo = F.max_pool2d(support.float(), 5, 1, 2) > 0
    boundary = halo & (-F.max_pool2d(-support.float(), 5, 1, 2) < 1)
    data["boundary_mae"] = masked(error, boundary)
    data["outside_mae"] = masked(error, ~support & (x > 1e-4))
    data["relative_l1"] = error.sum((-2, -1)) / gt.sum((-2, -1)).clamp_min(1e-6)
    data["relative_l1"][~support.any((1, 2))] = torch.nan
    for level, where in (
        ("0", multi == 0),
        ("1", multi == 1),
        ("2", multi == 2),
        ("3", multi == 3),
        ("4plus", multi >= 4),
    ):
        data["bin_" + level + "_mae"] = masked(error, where & (x > 1e-4))
    if "gates" in o:
        gates = o["gates"][0]
        for band, values in zip(["LL", "LH", "HL", "HH"], gates.unbind(1)):
            data["mean_" + band] = values.mean((-2, -1))
        data["entropy"] = -(gates * gates.clamp_min(1e-7).log()).sum(1).mean((-2, -1))
    # Measure the estimated layer itself for *both* variants, using one threshold.
    binary = y > 1e-4
    data["layer_dice"] = (
        2
        * (binary & support).sum((-1, -2))
        / (binary.sum((-1, -2)) + support.sum((-1, -2))).clamp_min(1)
    )
    aa, bb = display(y), display(gt)
    data["psnr"] = -10 * torch.log10((aa - bb).square().mean((-1, -2)).clamp_min(1e-12))
    data["ssim"] = torch.cat([ssim(p, q) for p, q in zip(aa.split(16), bb.split(16))])
    if not refined and (opt is None or opt.presence):
        prob = o["support"][0].sigmoid()
        hard = prob >= 0.5
        data["support_dice"] = (
            2
            * (hard & support).sum((-1, -2))
            / (hard.sum((-1, -2)) + support.sum((-1, -2))).clamp_min(1)
        )
        data["brier"] = (prob - support.float()).square().mean((-1, -2))
    if not refined and (opt is None or opt.uncertainty):
        scale = o["log_scale"][0].exp()
        data["raw_coverage95"] = masked((error <= 1.96 * scale).float(), support)
        data["raw_nll"] = masked(
            0.5 * ((error / scale) ** 2 + 2 * scale.log() + 1.837877), x > 1e-4
        )
    values = torch.stack(list(data.values()), 1).cpu().numpy()
    rows = []
    for j, ok in enumerate(valid.tolist()):
        if not ok:
            continue
        row = {k: float(v) if np.isfinite(v) else None for k, v in zip(data, values[j])}
        row["label"] = c.names[j]
        rows.append(row)
    organ = [r for r in rows if r["label"] != "residual" and r["fg_mae"] is not None]
    if not organ:
        raise ValueError(
            "No observed training-supported labels in evaluation view. Inspect coverage."
        )
    stats = summarize(organ, list(data))
    stats["conservation_max"] = float((y.sum(0) - x[0]).abs().max())
    stats["residual_mae"] = float(data["mae"][-1]) if valid[-1] else None
    stats["visible_labels"] = len(organ)
    for level, mask in (("1", multi == 1), ("2", multi == 2), ("3plus", multi >= 3)):
        area = mask & named
        stats[f"overlap_{level}_pixels"] = int(mask.sum())
        stats[f"overlap_{level}_mae"] = (
            float(error[:-1][area].mean()) if area.any() else None
        )
    # Fully observable tri-organ projections only. Unresolved attenuation is
    # the sum of all other channels, including the explicit residual.
    sources = [["heart"], ["lungs"] if "lungs" in c.names else LOBES, ["liver"]]
    indices = [[c.names.index(n) for n in names] for names in sources]
    tri_ok = bool(valid[sum(indices, [])].all())

    def tri(arr):
        return torch.stack([arr[idx].sum(0) for idx in indices])

    tri_y, tri_gt = tri(y), tri(gt)
    others = [i for i in range(len(c.names)) if i not in sum(indices, [])]
    tri_error = (tri_y - tri_gt).abs()
    stats["trio_observed"] = int(tri_ok)
    stats["trio_unresolved_mae"] = (
        float((y[others].sum(0) - gt[others].sum(0)).abs().mean()) if tri_ok else None
    )
    count = (tri_gt > 1e-4).sum(0)
    for n in range(4):
        where = (count == n) & (x[0] > 1e-4)
        stats[f"trio_n{n}_pixels"] = int(where.sum()) if tri_ok else None
        stats[f"trio_n{n}_mae"] = (
            float(tri_error[:, where].mean()) if tri_ok and where.any() else None
        )
    for j, name in enumerate(["heart", "lungs", "liver"]):
        stats[f"trio_{name}_mae"] = float(tri_error[j].mean()) if tri_ok else None
    return {"global": stats, "organs": rows}


def model_signature(c, variant):
    names = [PARENTS[variant], variant] if variant in PARENTS else [variant]
    return digest([manifest(c)["id"], *[sha(best_path(c, n)) for n in names]])


@torch.no_grad()
def evaluate(c, variant, split):
    """One atomic cache per projection. Regenerate aggregate reports after a restart."""
    directory = c.report / variant / split
    directory.mkdir(parents=True, exist_ok=True)
    sig = model_signature(c, variant)
    m = manifest(c)
    data = records(c, split)
    refined = variant in PARENTS
    net = den = None
    group_values = defaultdict(list)
    organs = defaultdict(lambda: defaultdict(list))
    final = directory / "views.csv"
    tmp = final.with_suffix(".tmp")
    writer = None
    with tmp.open("w", newline="", encoding="utf8") as f:
        for rec in tqdm(data, desc=f"{variant} · {split}", unit="view"):
            s, i, a = rec
            group = m["cases"][s]["group"]
            path = directory / "by_view" / s / f"v{i:03d}.json"
            try:
                r = read(path) if path.exists() else {}
            except ValueError:
                r = {}
            if r.get("identity") != sig:
                if net is None:
                    net = load_student(c, PARENTS.get(variant, variant))
                    if refined:
                        den = load_diffusion(c, variant, net)
                b = batch([getview(c, rec)], c.device)
                o = net(b["x"])
                pred = (
                    den.sample(b["x"], o, sample_seed(c, rec))[0]
                    if refined
                    else o["layers"]
                )
                r = view_metrics(c, b, o, pred, refined, net.opt)
                r.update(identity=sig, subject=s, group=group, angle=a)
                atomic_json(path, r)
            group_values[group].append(r["global"])
            for row in r["organs"]:
                out = dict(subject=s, group=group, angle=a, **row)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(out))
                    writer.writeheader()
                writer.writerow(out)
                organs[row["label"]][group].append(row)
    os.replace(tmp, final)
    keys = list(next(iter(group_values.values()))[0])
    groups = {g: summarize(v, keys) for g, v in group_values.items()}
    summary = summarize(list(groups.values()), keys)
    summary.update(
        unit=m["unit"],
        groups=len(groups),
        views=len(data),
        identity=sig,
        ci95={
            k: ci([r[k] for r in groups.values()], c)
            for k in ("fg_mae", "mae", "overlap_fg_mae", "layer_dice")
        },
    )
    rows = []
    fields = [
        k for k in next(iter(next(iter(organs.values())).values()))[0] if k != "label"
    ]
    for name in c.names:
        g = organs[name]
        z = [summarize(rs, fields) for rs in g.values()]
        rows.append(
            dict(
                label=name,
                groups=len(g),
                positive_groups=sum(r["fg_mae"] is not None for r in z),
                **summarize(z, fields),
            )
        )
    csvout(directory / "by_organ.csv", rows)
    csvout(directory / "by_group.csv", [dict(group=k, **v) for k, v in groups.items()])
    atomic_json(directory / "summary.json", summary)
    print(
        f"{variant} / {split} | {len(groups)} {m['unit']} groups | foreground MAE {summary['fg_mae']:.5f} | global MAE {summary['mae']:.5f}"
    )
    return summary


def select_model(c):
    """Lock on validation only. No test result or per-test label informs the choice."""
    a = evaluate(c, "full", "val")
    metrics = {"full": a}
    choice = "full"
    for name in ["diffusion"] + (["latent"] if c.latent else []):
        d = metrics[name] = evaluate(c, name, "val")
        better = d["fg_mae"] < metrics[choice]["fg_mae"] and d["mae"] <= a["mae"]
        if a["overlap_fg_mae"] is not None:
            better = (
                better
                and d["overlap_fg_mae"] is not None
                and d["overlap_fg_mae"] <= a["overlap_fg_mae"]
            )
        if better:
            choice = name
    out = {
        "choice": choice,
        "rule": "Lowest validation foreground MAE, no increase in macro MAE or available overlap MAE versus full",
        "candidates": list(metrics),
        **metrics,
    }
    atomic_json(c.report / "selection.json", out)
    print("Locked model:", choice)
    return choice


def locked(c):
    s = read(c.report / "selection.json")
    for name in s["candidates"]:
        if model_signature(c, name) != s[name]["identity"]:
            raise RuntimeError("Checkpoint changed. Run selection before the test.")
    return s["choice"]


def test(c, variant=None):
    if variant is None:
        locked(c)
        variants = read(c.report / "selection.json")["candidates"]
    else:
        variants = [variant]
    for split in ("test", "unseen"):
        for v in variants:
            evaluate(c, v, split)


def compare(c):
    """Paired group deltas against the same unrefined student on the same test groups."""
    choice = locked(c)
    output = []
    for split in ("test", "unseen"):

        def group_file(name):
            with (c.report / name / split / "by_group.csv").open() as f:
                return {r["group"]: r for r in csv.DictReader(f)}

        full = group_file("full")
        for name in dict.fromkeys(
            ["full", choice, "latent", "diffusion", "B11", *c.variants]
        ):
            summary = c.report / name / split / "summary.json"
            if not summary.exists():
                continue
            row = read(summary)
            if row["identity"] != model_signature(c, name):
                raise ValueError(f"Outdated metrics for {name}")
            alt = group_file(name)
            if set(alt) != set(full):
                raise ValueError("Mismatched evaluation groups")
            diff = [float(alt[g]["fg_mae"]) - float(full[g]["fg_mae"]) for g in full]
            lo, hi = ci(diff, c)
            output.append(
                dict(
                    model=name,
                    split=split,
                    selected=name == choice,
                    groups=len(diff),
                    **{
                        k: row[k]
                        for k in (
                            "fg_mae",
                            "mae",
                            "overlap_fg_mae",
                            "layer_dice",
                            "ssim",
                            "psnr",
                        )
                    },
                    trainable=read(c.ck / name / "config.json")["trainable"],
                    training_seconds_excluding_saves=sum(
                        x.get("step_seconds", 0.0)
                        for x in read(c.ck / name / "history.json")
                    )
                    * int(np.ceil(len(records(c, "train")) / c.batch)),
                    peak_train_mib=max(
                        (
                            x.get("peak_mib", 0.0)
                            for x in read(c.ck / name / "history.json")
                        ),
                        default=0.0,
                    )
                    or None,
                    paired_fg_delta_vs_full=mean(diff),
                    lower95=lo,
                    upper95=hi,
                )
            )
    csvout(c.report / "comparison.csv", output)
    print("Saved paired comparison to", c.report / "comparison.csv")
    return output
