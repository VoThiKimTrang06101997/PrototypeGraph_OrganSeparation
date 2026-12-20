"""An optional frozen-student correction experiment with independent checkpoint state."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm

from .checkpoint import atomic_json, atomic_save, batch_indices
from .contour_metrics import EPS, analyse, mean
from .multi_config import csvout, read, sha
from .multi_data import getview, manifest, records
from .multi_train import MultiJournal, batch, best_path, load_student, set_seed


class ContourHead(nn.Module):
    """Image detail + student context adjust each independent support logit and layer share."""

    def __init__(self, width, k):
        super().__init__()
        self.context = nn.Sequential(
            nn.Conv2d(width, 16, 1), nn.GroupNorm(4, 16), nn.SiLU()
        )
        self.detail = nn.Sequential(
            nn.Conv2d(2, 8, 3, padding=1), nn.GroupNorm(4, 8), nn.SiLU()
        )
        self.update = nn.Sequential(
            nn.Conv2d(24, 24, 3, padding=1),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, k * 2, 1),
        )
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)
        self.scale = nn.Parameter(torch.zeros(1, k, 1, 1))

    def forward(self, x, o):
        im = torch.log1p(x)
        detail = self.detail(torch.cat([im, im - F.avg_pool2d(im, 5, 1, 2)], 1))
        z = F.interpolate(
            self.context(o["features"]),
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        bias, delta = self.update(torch.cat([detail, z], 1)).chunk(2, 1)
        old = o["support"]
        support = old * (1 + 0.7 * self.scale.tanh()) + bias
        # The zero-initialized head starts at the trained student. Suppression on one
        # channel can free mass for another. Residual is included in conservation.
        change = 2 * delta.tanh() + 0.7 * (
            F.logsigmoid(support) - F.logsigmoid(old)
        ).clamp(-6, 6)
        logits = o["frac"].clamp_min(1e-20).log() + change
        frac = logits.masked_fill(~o["alive"][:, :, None, None], -torch.inf).softmax(1)
        return dict(support=support, layers=x * frac)


def objective(out, b):
    t = b["y"][:, :-1]
    valid = b["valid"][:, :-1].bool()
    y = out["layers"][:, :-1]
    l = out["support"][:, :-1]
    p = l.sigmoid()
    g = (t > EPS).float()
    err = (y - t).abs()

    def spatial(a):
        return a.sum((-2, -1))

    def avg(a, ok):
        return (a * ok).sum() / ok.sum().clamp_min(1)

    def region(a, mask):
        n = spatial(mask)
        return avg(spatial(a * mask) / n.clamp_min(1), valid & (n > 0))

    pos = valid & (spatial(g) > 0)
    dice = 1 - (2 * spatial(p * g) + 1) / (spatial(p) + spatial(g) + 1)
    bce = F.binary_cross_entropy_with_logits(l, g, reduction="none")
    focal = bce * (p - g).square()
    balanced = 0.5 * (region(focal, g) + region(focal, 1 - g))
    edge = F.max_pool2d(g, 5, 1, 2) + F.max_pool2d(-g, 5, 1, 2)
    overlap = ((g * valid[:, :, None, None]).sum(1, keepdim=True) >= 2).float()
    losses = dict(
        soft_dice_loss=avg(dice, pos),
        focal=balanced,
        edge=region(bce, edge),
        fg=region(err, g),
        overlap=region(err, g * overlap),
        outside=region(err, 1 - g),
    )
    loss = (
        losses["soft_dice_loss"]
        + 0.5 * balanced
        + 0.3 * losses["edge"]
        + 2 * losses["fg"]
        + losses["overlap"]
        + 0.4 * losses["outside"]
    )
    return loss, losses


def identity(c):
    return dict(
        data_id=manifest(c)["id"],
        version=c.version,
        student=sha(best_path(c, "full")),
        algorithm=sha(__file__),
        metric=sha(Path(__file__).with_name("contour_metrics.py")),
    )


def folders(c, tag):
    return c.ck / "contours" / tag, c.report / "contours" / tag


def grouped(rows, keys):
    by = defaultdict(list)
    for r in rows:
        by[r["group"]].append(r)
    detail = [
        dict(group=g, **{k: mean([r[k] for r in items]) for k in keys})
        for g, items in by.items()
    ]
    return detail, {k: mean([r[k] for r in detail]) for k in keys}


def check_groups(m):
    sets = defaultdict(set)
    for a in m["cases"].values():
        sets[a["group"]].add("cal" if a.get("calibration") else a["split"])
    if any(len(v) > 1 for v in sets.values()):
        raise ValueError("A group appears in multiple partitions")


def accepts(base, candidate):
    def lower(k):
        return base[k] is None or (candidate[k] is not None and candidate[k] <= base[k])

    return (
        candidate["dice"] is not None
        and base["dice"] is not None
        and candidate["dice"] > base["dice"]
        and lower("fg_mae")
        and lower("overlap_fg_mae")
    )


@torch.no_grad()
def validation(c, student, head=None):
    cases = manifest(c)["cases"]
    rows = []
    if head is not None:
        head.eval()
    for rec in tqdm(records(c, "val"), desc="Select on validation", leave=False):
        b = batch([getview(c, rec)], c.device)
        o = student(b["x"])
        if head is not None:
            o = head(b["x"], o)
        g = b["y"][0, :-1] > EPS
        p = o["support"][0, :-1] >= 0
        err = (b["y"][0, :-1] - o["layers"][0, :-1]).abs()
        valid = b["valid"][0, :-1].bool()

        def counts(t):
            return t.sum((-2, -1))

        ok = valid & (counts(g) > 0)

        def region(mask):
            n = counts(mask)
            sel = valid & (n > 0)
            return (
                float((counts(mask * err) / n.clamp_min(1))[sel].mean())
                if sel.any()
                else None
            )

        if ok.any():
            di = 2 * counts(p & g) / (counts(p) + counts(g)).clamp_min(1)
            rows.append(
                dict(
                    group=cases[rec[0]]["group"],
                    dice=float(di[ok].mean()),
                    fg_mae=region(g),
                    overlap_fg_mae=region(g & ((g & valid[:, None, None]).sum(0) >= 2)),
                )
            )
    if not rows:
        raise ValueError("No eligible validation targets")
    return grouped(rows, ["dice", "fg_mae", "overlap_fg_mae"])[1]


def train(c, tag, epochs=6, lr=0.001, stop_after=None):
    m = manifest(c)
    check_groups(m)
    items = records(c, "train")
    if not items or epochs < 1 or not 0 < lr < 1:
        raise ValueError("Check training records, learning rate and epochs")
    ck, folder = folders(c, tag)
    settings = dict(**identity(c), seed=c.seed, lr=lr, epochs=epochs, batch=1)
    set_seed(c.seed)
    student = load_student(c)
    head = ContourHead(c.width, c.k).to(c.device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.001)
    j = MultiJournal(ck, settings, {"net": head}, {"net": opt}, c.device, save_steps=1)
    j.archive = c.archive_steps
    base = validation(c, student)
    s = j.state
    while s["epoch"] < epochs:
        head.train()
        order = batch_indices(len(items), 1, c.seed + 937, s["epoch"])
        with tqdm(
            total=len(order),
            initial=s["batch"],
            desc=f"Contours {s['epoch'] + 1}/{epochs}",
            unit="view",
        ) as bar:
            for (index,) in order[s["batch"] :]:
                b = batch([getview(c, items[index])], c.device)
                with torch.no_grad():
                    o = student(b["x"])
                opt.zero_grad(set_to_none=True)
                loss, logs = objective(head(b["x"], o), b)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Invalid training loss")
                loss.backward()
                nn.utils.clip_grad_norm_(
                    head.parameters(), 2.0, error_if_nonfinite=True
                )
                opt.step()
                j.batch_done(dict(loss=loss, **logs))
                bar.update()
                if stop_after and s["step"] >= stop_after:
                    return
        scores = validation(c, student, head)
        j.finish_epoch(dict(val=scores, accepted=accepts(base, scores)))
    best = max(
        s["history"],
        key=lambda r: (accepts(base, r["val"]), r["val"]["dice"], -r["val"]["fg_mae"]),
    )
    epoch = ck / f"epoch_{best['epoch']:04d}.pt"
    if not epoch.exists() and best["epoch"] == s["epoch"]:
        j.save(epoch_end=True)
    state = torch.load(epoch, map_location="cpu", weights_only=True)
    if state["config"] != settings:
        raise RuntimeError("Stale head checkpoint")
    atomic_save(
        ck / "best.pt",
        dict(settings=settings, model=state["models"]["net"], epoch=best["epoch"]),
    )
    choice = "refined" if accepts(base, best["val"]) else "student"
    decision = dict(
        choice=choice,
        student=base,
        refined=best["val"],
        epoch=best["epoch"],
        settings=settings,
        best_sha=sha(ck / "best.pt"),
        rule="Higher validation support Dice at 0.50 and no increase in foreground or available overlap MAE",
    )
    atomic_json(folder / "decision.json", decision)
    print("Validation decision", decision)
    return decision


def load_head(c, tag):
    ck, folder = folders(c, tag)
    d = read(folder / "decision.json")
    if sha(ck / "best.pt") != d["best_sha"]:
        raise ValueError("Mismatch between locked decision and head")
    state = torch.load(ck / "best.pt", map_location="cpu", weights_only=True)
    if d["settings"] != state["settings"] or any(
        state["settings"][k] != v for k, v in identity(c).items()
    ):
        raise ValueError(
            "The saved contour head does not belong to this dataset and student"
        )
    head = ContourHead(c.width, c.k).to(c.device)
    head.load_state_dict(state["model"])
    return head.eval().requires_grad_(False), d


def evaluate_arrays(c, b, o, enabled):
    def n(t):
        return t[0].detach().float().cpu().numpy()

    return analyse(
        c.names,
        enabled,
        n(b["x"])[0],
        n(b["y"]),
        n(o["layers"]),
        n(o["support"].sigmoid()),
        n(b["valid"]),
    )


@torch.no_grad()
def benchmark(c, tag):
    """No parameter or threshold is chosen from held-out views."""
    m = manifest(c)
    check_groups(m)
    head, d = load_head(c, tag)
    net = load_student(c)
    folder = folders(c, tag)[1] / "paired"
    comparison = []
    for split in ["test", "unseen"]:
        detail, organs, groups = [], [], []
        for rec in tqdm(records(c, split), desc=split, unit="view"):
            sid, i, ang = rec
            b = batch([getview(c, rec)], c.device)
            o = net(b["x"])
            for model, out in [("student", o), ("refined", head(b["x"], o))]:
                a = evaluate_arrays(c, b, out, m["enabled"])
                meta = dict(
                    model=model,
                    group=m["cases"][sid]["group"],
                    scan=sid,
                    view=i,
                    angle=ang,
                )
                detail.append(dict(**meta, **a["summary"]))
                organs.extend(dict(**meta, **r) for r in a["rows"])
        if not detail:
            continue
        keys = [
            k for k in a["summary"] if k not in ["scored_channels", "positive_channels"]
        ]
        for model in ["student", "refined"]:
            gg, r = grouped([q for q in detail if q["model"] == model], keys)
            groups.extend(dict(model=model, **q) for q in gg)
            comparison.append(
                dict(
                    split=split,
                    model=model,
                    chosen=model == d["choice"],
                    groups=len(gg),
                    **r,
                )
            )
        by = {(g["model"], g["group"]): g for g in groups}
        paired = []
        for key in keys:
            ds = []
            for g in sorted(set(g["group"] for g in groups)):
                u, v = [by[t, g][key] for t in ("student", "refined")]
                if u is not None and v is not None:
                    ds.append(v - u)
            interval = [None, None]
            if len(ds) > 1:
                rng = np.random.default_rng(c.seed)
                interval = np.percentile(
                    rng.choice(ds, (c.bootstrap, len(ds))).mean(1), [2.5, 97.5]
                ).tolist()
            paired.append(
                dict(
                    metric=key,
                    paired_groups=len(ds),
                    refined_minus_student=mean(ds),
                    lower95=interval[0],
                    upper95=interval[1],
                )
            )
        for name, rows in [
            ("views", detail),
            ("groups", groups),
            ("paired", paired),
            ("organ_views", organs),
        ]:
            if rows:
                csvout(folder / split / (name + ".csv"), rows)
        agg = []
        for model in ("student", "refined"):
            for label in c.names[:-1]:
                rows = [
                    x
                    for x in organs
                    if x["label"] == label and x["model"] == model and x["ref_pixels"]
                ]
                gr, stats = grouped(
                    rows,
                    [
                        "dice",
                        "iou",
                        "boundary_f1_2px",
                        "hd95_px",
                        "fg_mae",
                        "overlap_fg_mae",
                        "layer_dice",
                    ],
                )
                agg.append(
                    dict(model=model, label=label, positive_groups=len(gr), **stats)
                )
        csvout(folder / split / "by_organ.csv", agg)
    if not comparison:
        raise ValueError("No held-out records")
    csvout(folder / "comparison.csv", comparison)
    atomic_json(folder / "lock.json", d)
    print("Paired analysis", folder)
