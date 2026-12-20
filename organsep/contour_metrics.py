"""Multi-label projection metrics. The last axis of the label list is residual."""

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt

EPS = 1e-4


def ratio(n, d):
    return float(n / d) if d else None


def mean(xs):
    a = [v for v in xs if v is not None and np.isfinite(v)]
    return float(np.mean(a)) if a else None


def scores(gt, pred):
    tp = int(np.count_nonzero(gt & pred))
    g, p = int(gt.sum()), int(pred.sum())
    return dict(
        ref_pixels=g,
        pred_pixels=p,
        tp=tp,
        fp=p - tp,
        fn=g - tp,
        dice=ratio(2 * tp, g + p),
        iou=ratio(tp, g + p - tp),
        precision=ratio(tp, p),
        recall=ratio(tp, g),
    )


def boundary(gt, pred, tol=2):
    """Symmetric contour F1 and robust Hausdorff distance in detector pixels."""
    if not gt.any() or not pred.any():
        return dict(
            boundary_f1_2px=0.0 if gt.any() or pred.any() else None, hd95_px=None
        )
    a, b = (x & ~binary_erosion(x) for x in (gt, pred))
    ab = distance_transform_edt(~b)[a]
    ba = distance_transform_edt(~a)[b]
    rec, prec = (float((d <= tol).mean()) for d in (ab, ba))
    return dict(
        boundary_f1_2px=2 * prec * rec / max(prec + rec, 1e-10),
        hd95_px=float(max(np.percentile(ab, 95), np.percentile(ba, 95))),
    )


def analyse(names, enabled, x, target, layers, prob, valid, threshold=0.5):
    # Independent sigmoid channels can overlap. No argmax and no GT-based masking of predictions.
    k = len(names)
    if names[-1] != "residual" or len(set(names)) != k or x.ndim != 2:
        raise ValueError(
            "Expected unique named structures followed by residual and a 2D detector"
        )
    active = np.asarray(enabled, bool).copy()
    ok = np.asarray(valid, bool) & active
    if ok.shape != (k,) or active.shape != (k,):
        raise ValueError("Invalid channel flags")
    active[-1] = ok[-1] = False
    if not np.isfinite(x).all() or x.min() < -1e-6:
        raise ValueError("Invalid input")
    for a in (target, layers, prob):
        if a.shape != (k, *x.shape) or not np.isfinite(a).all() or a.min() < -1e-6:
            raise ValueError("Bad layer shape, range or non-finite data")
    if prob.max() > 1.00001 or not 0 < threshold < 1:
        raise ValueError("Check probabilities and threshold")
    if not np.allclose(target.sum(0), x, rtol=2e-4, atol=0.0015):
        raise ValueError("The reference does not sum to the supplied projection")
    gt = target > EPS
    pred = (prob >= threshold) & active[:, None, None]
    truth_n = gt[ok].sum(0)
    pred_n = pred[ok].sum(0)
    rows = []
    for j, n in enumerate(names[:-1]):
        if not ok[j]:
            continue
        g, p = gt[j], pred[j]
        ov = g & (truth_n >= 2)
        err = np.abs(layers[j] - target[j])
        rows.append(
            dict(
                label=n,
                **scores(g, p),
                **boundary(g, p),
                layer_dice=scores(g, layers[j] > EPS)["dice"],
                brier=float(((prob[j] - g) ** 2).mean()),
                fg_mae=ratio(err[g].sum(), g.sum()),
                overlap_fg_mae=ratio(err[ov].sum(), ov.sum()),
                overlap_pixels=int(ov.sum()),
                overlap_recall=ratio((ov & p).sum(), ov.sum()),
            )
        )
    report = {
        key: mean([r[key] for r in rows if r["ref_pixels"]])
        for key in [
            "dice",
            "iou",
            "boundary_f1_2px",
            "hd95_px",
            "layer_dice",
            "fg_mae",
            "overlap_fg_mae",
            "overlap_recall",
        ]
    }
    report.update(
        scored_channels=int(ok.sum()),
        positive_channels=int(gt[ok].any((1, 2)).sum()),
        overlap_dice=scores(truth_n >= 2, pred_n >= 2)["dice"] if ok.any() else None,
        overlap_count_mae=float(np.abs(pred_n.astype(float) - truth_n).mean())
        if ok.any()
        else None,
        max_sum_error=float(abs(layers.sum(0) - x).max()),
    )
    return dict(
        x=x,
        gt=gt,
        pred=pred,
        valid=ok,
        true_count=truth_n,
        pred_count=pred_n,
        rows=rows,
        summary=report,
    )


def pair_table(names, a):
    """Unordered pairs of scorable structures with shared rays in either map."""
    ids = np.flatnonzero(a["valid"])
    rows = []
    for ix, i in enumerate(ids):
        g, p = a["gt"][i], a["pred"][i]
        for j in ids[ix + 1 :]:
            ref = g & a["gt"][j]
            pred = p & a["pred"][j]
            if not ref.any() and not pred.any():
                continue
            rows.append(dict(a=names[i], b=names[j], **scores(ref, pred)))
    return sorted(rows, key=lambda d: -d["ref_pixels"])
