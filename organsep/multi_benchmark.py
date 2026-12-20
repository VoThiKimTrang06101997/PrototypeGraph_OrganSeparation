"""Independent detector shifts, external CT cohorts, compute and calibration checks."""

from collections import defaultdict
from time import perf_counter
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from nibabel.processing import resample_from_to, resample_to_output
from tqdm.auto import tqdm

from .checkpoint import atomic_json
from .geometry import attenuation, project, ransac_dlt
from .multi_config import LOBES, csvout, read
from .multi_data import getview, manifest, records, rows, sparse_project, volume
from .multi_eval import ci, locked, summarize, view_metrics
from .multi_latent import PARENTS
from .multi_train import batch, load_diffusion, load_student, sample_seed

EXTERNAL = {
    "CT-ORG": {1: "liver", 3: "lungs"},
    "AMOS22": {
        1: "spleen",
        2: "kidney_right",
        3: "kidney_left",
        4: "gallbladder",
        5: "esophagus",
        6: "liver",
        7: "stomach",
        8: "aorta",
        9: "inferior_vena_cava",
        10: "pancreas",
        11: "adrenal_gland_right",
        12: "adrenal_gland_left",
        13: "duodenum",
        14: "urinary_bladder",
    },
}


def predictor(c):
    key = locked(c)
    net = load_student(c)
    den = load_diffusion(c, key, net) if key in PARENTS else None

    def run(x, seed):
        o = net(x)
        y = o["layers"] if den is None else den.sample(x, o, seed)[0]
        return o, y

    return run


def planes(c, volume_data, angle, energy=1.0):
    hu = torch.tensor(volume_data["hu"], device=c.device)
    lab = torch.tensor(volume_data["labels"], device=c.device)
    mu = attenuation(hu)
    # Illustrative material-dependent attenuation perturbation, not measured kVp.
    if energy != 1.0:
        mu = mu * (1 + (energy - 1) * (hu / 1000).clamp(-0.5, 1))
    return sparse_project(mu, lab, volume_data["spacing"], angle, c)


@torch.no_grad()
def audit(c):
    case = records(c, "train")[0][0]
    v = volume(c, case)
    log = []
    for a in c.angles[:2]:
        y = planes(c, v, a)
        mu = attenuation(torch.tensor(v["hu"]))
        independent = project(
            mu[None],
            v["spacing"],
            a,
            c.size,
            c.samples,
            c.geometry,
            c.chunk,
            backend=c.renderer,
        )
        diff = (y.sum(0).cpu() - independent[0]).abs()
        if diff.max() > 1e-3 + independent.max() * 1e-4:
            raise RuntimeError("CPU projector mismatch")
        log.append(
            dict(
                scan=case,
                angle=a,
                backend=c.renderer,
                max_abs=float(diff.max()),
                mean_abs=float(diff.mean()),
            )
        )
    # Phantom rays through 20 mm water in the central detector pixel.
    mu = attenuation(torch.zeros(10, 10, 10))
    central = float(
        project(
            mu[None], [2.0, 2.0, 2.0], 0, 33, 128, "parallel", 128, backend=c.renderer
        )[0, 16, 16]
    )
    marker = torch.zeros_like(mu)
    marker[7:9, :, 7:9] = 1
    im = project(
        marker[None], [2.0, 2.0, 2.0], 0, 33, 128, "parallel", 128, backend=c.renderer
    )[0]
    center = (im > 0).nonzero().float().mean(0)
    if abs(central - 0.4) > 0.002 or not (center[0] < 16 and center[1] > 16):
        raise RuntimeError("Phantom units/orientation check failed")
    atomic_json(
        c.report / "numerical_audit.json",
        dict(water_20mm=central, marker_row_col=center.tolist(), agreement=log),
    )


@torch.no_grad()
def robustness(c):
    run = predictor(c)
    groups = manifest(c)["cases"]
    domains = {r["subject"]: r["domain"] for r in rows(c.domain_map)}
    output = []
    for rec in tqdm(records(c, "test"), desc="Acquisition shifts"):
        b = batch([getview(c, rec)], c.device)
        x, y = b["x"], b["y"]
        seed = sample_seed(c, rec)
        rng = torch.Generator(device=c.device).manual_seed(seed)
        v = volume(c, rec[0])

        def shifts():
            yield "clean", x, y
            yield "exposure_gain", (x * 1.1), y
            counts = torch.poisson(30000 * torch.exp(-x), generator=rng)
            yield "poisson", (-torch.log((counts + 0.5) / 30000)).clamp_min(0), y
            blur = F.avg_pool2d(
                torch.exp(-x), 9, stride=1, padding=4, count_include_pad=False
            )
            yield (
                "scatter",
                -(0.92 * torch.exp(-x) + 0.08 * blur).clamp(1e-8, 1).log(),
                y,
            )
            d = c.size // 8
            yield (
                "crop",
                F.pad(x[:, :, d:-d, d:-d], [d] * 4),
                F.pad(y[:, :, d:-d, d:-d], [d] * 4),
            )
            for k, angle, factor in [
                ("pose", rec[2] + 7.5, 1.0),
                ("energy_surrogate", rec[2], 1.15),
            ]:
                rerender = planes(c, v, angle, factor)[None]
                yield k, rerender.sum(1, keepdim=True), rerender

        for name, noisy, target in shifts():
            o, pred = run(noisy, seed)
            truth = target.sum(1, keepdim=True)
            m = view_metrics(c, {**b, "x": truth, "y": target}, o, pred, True)["global"]
            output.append(
                dict(
                    subject=rec[0],
                    group=groups[rec[0]]["group"],
                    domain=domains.get(rec[0], "unknown"),
                    angle=rec[2],
                    condition=name,
                    sum_error_input=float(
                        (pred.sum(1, keepdim=True) - noisy).abs().mean()
                    ),
                    **m,
                )
            )
    csvout(c.report / "robustness_views.csv", output)
    summary = []
    for domain, cond in sorted(set((r["domain"], r["condition"]) for r in output)):
        vals = defaultdict(list)
        for row in output:
            if row["domain"] == domain and row["condition"] == cond:
                vals[row["group"]].append(row)
        keys = [
            "fg_mae",
            "mae",
            "overlap_fg_mae",
            "boundary_mae",
            "ssim",
            "psnr",
            "sum_error_input",
        ]
        by = [summarize(x, keys) for x in vals.values()]
        lo, hi = ci([r["fg_mae"] for r in by], c)
        summary.append(
            dict(
                domain=domain,
                condition=cond,
                groups=len(vals),
                lower95=lo,
                upper95=hi,
                **summarize(by, keys),
            )
        )
    csvout(c.report / "robustness.csv", summary)


def external_case(c, row):
    if row["modality"].upper() != "CT":
        raise ValueError("Only annotated CT scans are eligible")
    mapping = EXTERNAL[row["dataset"]]
    ct = nib.load(row["ct"])
    seg = nib.load(row["label"])
    if len(ct.shape) != 3 or len(seg.shape) != 3:
        raise ValueError("Use 3D CT and integer labels")
    step = max(
        np.linalg.norm(ct.affine[:3, :3] * np.array(ct.shape), ord=np.inf)
        / (c.max_axis - 2),
        min(ct.header.get_zooms()[:3]),
    )
    ct = resample_to_output(ct, voxel_sizes=[step] * 3, order=1, cval=-1000)
    seg = resample_from_to(seg, (ct.shape, ct.affine), order=0, cval=0)
    label = np.asarray(seg.dataobj).T
    if not np.isfinite(label).all() or not np.all(label == np.rint(label)):
        raise ValueError("Invalid external labels")
    hu = np.asarray(ct.dataobj, dtype="float32").T.copy()
    if not np.isfinite(hu).all():
        raise ValueError("Non-finite external attenuation")
    enabled = manifest(c)["enabled"]
    ids = {}
    masks = []
    remaining = torch.ones(hu.shape, dtype=torch.bool)
    for num, name in mapping.items():
        members = LOBES if name == "lungs" and "lungs" not in c.names else [name]
        if not all(s in c.names and enabled[c.names.index(s)] for s in members):
            continue
        mask = torch.tensor(label == num)
        if not mask.any():
            continue
        ids[name] = [c.names.index(s) for s in members]
        masks.append(mask)
        remaining &= ~mask
    if not masks:
        raise RuntimeError("No shared supported anatomical label")
    ids["unresolved"] = [j for j in range(c.k) if j not in sum(ids.values(), [])]
    mu = attenuation(torch.from_numpy(hu).clamp(-1000, 4000).to(c.device))
    compact = torch.full(hu.shape, len(masks), dtype=torch.long)
    for j, mask in enumerate(masks):
        compact[mask] = j
    cfg = SimpleNamespace(**{**vars(c), "k": len(ids)})
    return ids, lambda ang: sparse_project(
        mu, compact.to(c.device), [step] * 3, ang, cfg
    )


@torch.no_grad()
def external(c, path):
    items = rows(path)
    if not items:
        raise ValueError("Provide an external CSV")
    run = predictor(c)
    out = []
    for row in tqdm(items, desc="External labeled CT"):
        ids, render = external_case(c, row)
        for j, angle in enumerate(c.angles):
            target = render(angle)
            x = target.sum(0, keepdim=True)[None]
            _, pred = run(x, sample_seed(c, (row["subject"], j, angle)))
            pred = torch.stack([pred[0, indices].sum(0) for indices in ids.values()])
            for n, key in enumerate(ids):
                e = (pred[n] - target[n]).abs()
                fg = target[n] > 1e-4
                out.append(
                    dict(
                        dataset=row["dataset"],
                        subject=row["subject"],
                        group=row["group"],
                        angle=angle,
                        label=key,
                        mae=float(e.mean()),
                        rmse=float(e.square().mean().sqrt()),
                        fg_mae=float(e[fg].mean()) if fg.any() else None,
                    )
                )
    csvout(c.report / "external_views.csv", out)
    agg = []
    for ds, name in sorted(set((r["dataset"], r["label"]) for r in out)):
        group = defaultdict(list)
        for r in out:
            if (r["dataset"], r["label"]) == (ds, name):
                group[r["group"]].append(r)
        keys = ["mae", "rmse", "fg_mae"]
        stats = [summarize(rs, keys) for rs in group.values()]
        lo, hi = ci([s["fg_mae"] for s in stats], c)
        agg.append(
            dict(
                dataset=ds,
                label=name,
                groups=len(group),
                lower95=lo,
                upper95=hi,
                **summarize(stats, keys),
            )
        )
    csvout(c.report / "external.csv", agg)


def homography(c, path):
    pairs = rows(path)
    xy = np.array([[float(r[k]) for k in ("x", "y", "u", "v")] for r in pairs])
    if len(pairs) < 4 or not np.isfinite(xy).all():
        raise ValueError("At least four valid planar matches required")
    H, keep, err = ransac_dlt(xy[:, :2], xy[:, 2:], seed=c.seed)
    atomic_json(
        c.report / "homography.json",
        dict(
            H=H.tolist(),
            inliers=keep.tolist(),
            median_inlier_px=float(np.median(err[keep])),
        ),
    )


@torch.inference_mode()
def profile(c, variant="full"):
    gpu = c.device.startswith("cuda")

    def sync():
        if gpu:
            torch.cuda.synchronize()

    parent = PARENTS.get(variant, variant)
    net = load_student(c, parent)
    den = load_diffusion(c, variant, net) if variant in PARENTS else None
    result = []
    for n in c.profile_sizes:
        if n % 16 or n < 32:
            raise ValueError("Profile size must be divisible by 16")
        if gpu:
            torch.cuda.reset_peak_memory_stats()

        def run():
            o = net(x)
            if den is not None:
                return den.sample(x, o, c.seed)[0]
            return o["layers"]

        row = dict(
            model=variant,
            size=n,
            device=c.device,
            parameters=sum(
                p.numel() for m in (net, den) if m is not None for p in m.parameters()
            ),
            milliseconds=None,
            fps=None,
            peak_mib=None,
            estimated_gflop=None,
            status="ok",
        )
        try:
            x = torch.rand(1, 1, n, n, device=c.device)
            for _ in range(2):
                run()
            sync()
            t = perf_counter()
            for _ in range(5):
                run()
            sync()
            row["milliseconds"] = 200 * (perf_counter() - t)
            row["fps"] = 1000 / row["milliseconds"]
            if gpu:
                row["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True
            ) as prof:
                run()
            row["estimated_gflop"] = (
                sum(r.flops or 0 for r in prof.key_averages()) / 1e9
            )
        except torch.cuda.OutOfMemoryError:
            row["status"] = "CUDA OOM"
            torch.cuda.empty_cache()
        result.append(row)
        csvout(c.report / f"profile_{variant}.csv", result)
    return result


@torch.inference_mode()
def prompt_study(c, path, variant="full"):
    """Evaluate externally supplied user cues. Never manufacture test prompts from a reference mask."""
    from .multi_auxiliary import user_prompts

    net = load_student(c, variant)
    if not net.opt.prompt:
        raise ValueError("Choose B10_point or full with prompt enabled")
    items = read(path)
    if not isinstance(items, list) or not items:
        raise ValueError("Expected an array of prompted views")
    allowed = {
        (s, i): (s, i, a)
        for split in ("test", "unseen")
        for s, i, a in records(c, split)
    }
    groups = manifest(c)["cases"]
    out = []
    for item in tqdm(items, desc="Paired prompt study"):
        rec = allowed[(item["subject"], item["index"])]
        b = batch([getview(c, rec)], c.device)
        x = b["x"]
        heat, flags = user_prompts(c, item, x)
        if heat is None and not flags.any():
            raise ValueError("Each view needs at least one user cue")
        values = []
        for hints, absent in [(None, None), (heat, flags)]:
            o = net(x, hints, absent)
            values.append(view_metrics(c, b, o, o["layers"], False, net.opt)["global"])
        out.append(
            dict(
                group=groups[rec[0]]["group"],
                subject=rec[0],
                angle=rec[2],
                before=values[0]["fg_mae"],
                after=values[1]["fg_mae"],
                delta=values[1]["fg_mae"] - values[0]["fg_mae"],
            )
        )
    csvout(c.report / f"{variant}_prompt_study.csv", out)
    vals = defaultdict(list)
    for row in out:
        vals[row["group"]].append(row["delta"])
    diff = [float(np.mean(v)) for v in vals.values()]
    atomic_json(
        c.report / f"{variant}_prompt_summary.json",
        {"groups": len(diff), "delta": float(np.mean(diff)), "ci95": ci(diff, c)},
    )
