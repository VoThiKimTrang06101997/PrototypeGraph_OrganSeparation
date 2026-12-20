"""Validation-only scaling and threshold selection. All error magnitudes are in layer units."""

import numpy as np
import torch
from tqdm.auto import tqdm

from .checkpoint import atomic_json
from .multi_config import csvout, read
from .multi_data import getview, manifest, records
from .multi_eval import locked, model_signature
from .multi_latent import PARENTS
from .multi_train import batch, load_diffusion, load_student, sample_seed


def binned_diagnostics(h):
    n, pos, prob, sq = h
    neg = n - pos
    total = n.sum()
    if not total:
        return dict(
            auroc=None,
            auprc=None,
            brier=None,
            ece=None,
            sensitivity=None,
            specificity=None,
        )
    tp = pos[::-1].cumsum()
    fp = neg[::-1].cumsum()
    p, tp0 = pos.sum(), neg.sum()
    auc = ((neg.cumsum() - 0.5 * neg) * pos).sum() / (p * tp0) if p and tp0 else None
    ap = (tp / np.maximum(tp + fp, 1) * pos[::-1]).sum() / p if p else None
    return dict(
        auroc=auc,
        auprc=ap,
        brier=sq.sum() / total,
        ece=np.abs(pos - prob).sum() / total,
        sensitivity=pos[len(n) // 2 :].sum() / p if p else None,
        specificity=neg[: len(n) // 2].sum() / tp0 if tp0 else None,
    )


def hist(y, p, mask, bins=100):
    k = len(p)
    h = torch.zeros(k, 4, bins, device=p.device)
    idx = (p.flatten(1) * bins).long().clamp(0, bins - 1)
    for i, values in enumerate([torch.ones_like(p), y, p, (p - y).square()]):
        h[:, i].scatter_add_(1, idx, (values * mask).flatten(1))
    return h.double().cpu().numpy()


def fit_factors(sums, counts):
    return np.sqrt(
        np.clip(
            np.divide(sums, counts, out=np.ones_like(sums), where=counts > 0), 1e-6, 1e6
        )
    )


@torch.no_grad()
def calibrate(c, variant=None):
    selected = variant or locked(c)
    parent = PARENTS.get(selected, selected)
    net = load_student(c, parent)
    if not net.opt.uncertainty:
        raise ValueError("Requires a trained variance head")
    gen = load_diffusion(c, selected, net) if selected in PARENTS else None

    def predict(rec):
        b = batch([getview(c, rec)], c.device)
        o = net(b["x"])
        y = (
            o["layers"]
            if gen is None
            else gen.sample(b["x"], o, sample_seed(c, rec))[0]
        )
        error = (y - b["y"]).abs()[0]
        valid = b["valid"][0, :, None, None] & (b["x"][0] > 1e-4)
        return b, o, error, valid, o["log_scale"][0].exp()

    root = c.report / "calibration" / selected
    root.mkdir(exist_ok=True, parents=True)
    cal = records(c, "calibration")
    sums = np.zeros(c.k)
    cnt = np.zeros(c.k)
    samples = []
    for rec in tqdm(cal, desc=selected + " | fit on validation"):
        b, o, e, m, s = predict(rec)
        sums += ((e / s).square() * m).sum((-2, -1)).cpu().numpy()
        cnt += m.sum((-2, -1)).cpu().numpy()
        # Systematic subsample per view for the pooled 90% coverage threshold.
        samples.append(
            np.stack(
                [
                    v[:: max(1, v.numel() // 256)][:256].cpu().numpy()
                    for v in [s[m], m.nonzero()[:, 0]]
                ],
                1,
            )
        )
    factor = fit_factors(sums, cnt)
    pts = np.concatenate(samples)
    if not len(pts):
        raise ValueError("No labeled calibration pixels")
    threshold = float(np.quantile(pts[:, 0] * factor[pts[:, 1].astype(int)], 0.9))
    out = {
        "selected": selected,
        "identity": model_signature(c, selected),
        "scale": factor.tolist(),
        "fitted": (cnt > 0).tolist(),
        "threshold": threshold,
        "reserved_groups": any(r["calibration"] for r in manifest(c)["cases"].values()),
        "rule": "Retain calibrated SD at or below the validation 90th percentile, unknown classes abstain.",
    }
    atomic_json(root / "fit.json", out)
    f = torch.tensor(factor, device=c.device, dtype=torch.float32)[:, None, None]
    for split in ("test", "unseen"):
        hh = np.zeros((c.k, 4, 100))
        pres = np.zeros_like(hh)
        counters = np.zeros((c.k, 12))
        risk = np.zeros((3, 256))
        for rec in tqdm(records(c, split), desc=selected + " | reliability " + split):
            b, o, e, m, s = predict(rec)
            gt = b["y"][0] > 1e-4
            hh += hist(gt.float(), o["support"][0].sigmoid(), m)
            pres += hist(
                gt.any((1, 2)).float()[:, None],
                o["presence"][0].sigmoid()[:, None],
                b["valid"][0, :, None],
            )
            sig = (s * f).clamp_min(1e-6)
            keep = (sig <= threshold) & torch.tensor(cnt > 0, device=c.device)[
                :, None, None
            ]
            nll = 0.5 * ((e / sig).square() + 2 * sig.log() + 1.837877)
            for j, value in enumerate(
                [
                    m,
                    nll,
                    e,
                    e <= 1.96 * sig,
                    sig,
                    keep,
                    keep * e,
                    gt.float(),
                    e.square(),
                    sig.square(),
                    sig * e,
                    e / sig,
                ]
            ):
                counters[:, j] += (value * m).sum((1, 2)).cpu().numpy()
            bin_idx = ((sig.log() + 12) * 12).long().clamp(0, 255)
            for j, value in enumerate([m, e, sig]):
                risk[j] += (
                    torch.zeros(256, device=c.device)
                    .scatter_add_(0, bin_idx.flatten(), (m * value).float().flatten())
                    .cpu()
                    .numpy()
                )
        rows = []
        for k, key in enumerate(c.names):
            n, nll, err, cov, sd, kept, err_keep, pos, sqerr, sqsd, cross, norm_err = (
                counters[k]
            )
            denom = (n * sqerr - err**2) * (n * sqsd - sd**2)
            corr = (
                float(np.clip((n * cross - err * sd) / np.sqrt(denom), -1, 1))
                if denom > 0
                else None
            )
            rows.append(
                dict(
                    label=key,
                    normalized_mae=norm_err / n if n else None,
                    error_sd_correlation=corr,
                    pixels=int(n),
                    positives=int(pos),
                    fit_count=int(cnt[k]),
                    factor=factor[k],
                    nll=nll / n if n else None,
                    coverage95=cov / n if n else None,
                    mean_sd=sd / n if n else None,
                    mae=err / n if n else None,
                    retained=kept / n if n else None,
                    retained_mae=err_keep / kept if kept else None,
                    **binned_diagnostics(hh[k]),
                    **{
                        "presence_" + key: val
                        for key, val in binned_diagnostics(pres[k]).items()
                    },
                )
            )
        csvout(root / (split + "_metrics.csv"), rows)
        positive = hh.sum(0)
        curve = [
            dict(confidence=p / n, observed=t / n, pixels=int(n))
            for n, t, p, _ in positive.T
            if n > 0
        ]
        csvout(root / (split + "_reliability.csv"), curve)
        total = risk[0].sum()
        selective = [
            dict(coverage=n / total, risk_mae=e / n, mean_sd=s / n)
            for (n, e, s), mass in zip(risk.cumsum(1).T, risk[0])
            if mass > 0
        ]
        csvout(root / (split + "_risk.csv"), selective)
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
        ax[0].plot([0, 1], [0, 1], "--", color=".6")
        ax[0].plot(
            [r["confidence"] for r in curve],
            [r["observed"] for r in curve],
            color="#127372",
        )
        ax[0].set(
            xlabel="Support probability",
            ylabel="Observed frequency",
            title="Support reliability",
            xlim=(0, 1),
            ylim=(0, 1),
        )
        ax[1].plot(
            [r["coverage"] for r in selective],
            [r["risk_mae"] for r in selective],
            color="#b45823",
        )
        ax[1].set(
            xlabel="Retained pixel fraction",
            ylabel="Layer MAE",
            title="Risk and coverage",
            xlim=(0, 1),
        )
        fig.savefig(root / (split + "_curves.png"), dpi=150)
        plt.close(fig)
    return out


@torch.inference_mode()
def ensemble(c):
    """Optional independent seeds, checked for consistent splits and label order."""
    from copy import copy
    from pathlib import Path

    configs = [c]
    for folder in c.ensemble_runs:
        obj = copy(c)
        obj.run = Path(folder).resolve()
        obj.ck = obj.run / "checkpoints"
        obj.data = obj.run / "dataset"
        obj.report = obj.run / "results"
        protocol = read(obj.run / "protocol.json")
        if {k: v for k, v in protocol.items() if k != "seed"} != {
            k: v for k, v in c.spec.items() if k != "seed"
        }:
            raise ValueError("Protocol or source mismatch")
        obj.seed = protocol["seed"]
        if manifest(obj)["cases"] != manifest(c)["cases"]:
            raise ValueError("Group mismatch")
        if manifest(obj)["enabled"] != manifest(c)["enabled"]:
            raise ValueError("Training coverage mismatch")
        configs.append(obj)
    if len(configs) < 2 or len(set(obj.seed for obj in configs)) != len(configs):
        raise ValueError("Choose distinct initialization seeds")
    models = [load_student(obj) for obj in configs]
    results = []
    for split in ["test", "unseen"]:
        for rec in tqdm(records(c, split), desc="Multi-seed student ensemble"):
            b = batch([getview(c, rec)], c.device)
            outputs = [model(b["x"]) for model in models]
            layers = torch.stack([o["layers"] for o in outputs])
            pred = layers.mean(0)
            between = layers.var(0, unbiased=False)
            within = torch.stack([(2 * o["log_scale"]).exp() for o in outputs]).mean(0)
            m = b["valid"][:, :, None, None] & (b["x"] > 1e-4)
            err = (pred - b["y"]).abs()
            results.append(
                dict(
                    split=split,
                    subject=rec[0],
                    angle=rec[2],
                    students=len(models),
                    mae=float(err[m].mean()),
                    epistemic_variance=float(between[m].mean()),
                    aleatoric_variance=float(within[m].mean()),
                    coverage95=float(
                        (err[m] <= 1.96 * (within + between)[m].sqrt()).float().mean()
                    ),
                )
            )
    csvout(c.report / "ensemble.csv", results)
