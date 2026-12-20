"""Controlled comparisons in Tables IV, V, XI and XII. No evaluation data choose a variant."""

from dataclasses import asdict, dataclass, replace

from .checkpoint import atomic_json


@dataclass(frozen=True)
class Method:
    decoder: str = "exact"
    protos: int = 0
    contrast: bool = False
    ema: bool = False
    graph: str = "off"
    presence: bool = False
    uncertainty: bool = False
    vq: str = "off"
    frequency: int = 0
    kd: int = 0
    extra: str = ""
    vision: str = "cnn"
    text: bool = False
    prompt: bool = False
    equiv: bool = False
    multiview: bool = False
    deform: bool = False
    overlap: bool = True
    stage: bool = False


BASES = [
    "B0",
    "B1",
    "B2",
    "B3_M2",
    "B3_M4",
    "B3_M8",
    "B4",
    "B5",
    "B6",
    "B7",
    "B8",
    "B9",
    "B10_text",
    "B10_point",
    "B12_eq",
    "B12_mv",
    "B13",
    "sum_only",
    "mask_only",
    "matched_cnn",
    "matched_mlp",
    "random_edges",
    "robust_total",
    "deform",
]
FILTERS = [f"F{i}" for i in range(5)]
KDS = [f"KD{i}" for i in range(7)] + ["KD7_cwd", "KD7_mgd", "KD7_vq"]
BACKBONES = ["cnn", "convnext", "rad-dino", "dinov3"]
REMOVALS = [
    "no_proto",
    "no_graph",
    "no_kd",
    "no_vq",
    "no_frequency",
    "no_clip",
    "no_vision",
    "single_proto",
    "no_cross",
    "no_overlap",
    "no_contrast",
    "no_ema",
    "no_equivariance",
    "no_multiview",
    "no_prompts",
    "no_uncertainty",
    "no_presence",
]
ALL_STUDIES = BASES + FILTERS + KDS + BACKBONES + REMOVALS


def methods(c):
    m = {
        "baseline": Method(),
        "B0": Method(decoder="direct"),
        "sum_only": Method(decoder="direct", overlap=False),
        "B1": Method(),
        "mask_only": Method(decoder="mask"),
        "robust_total": Method(decoder="robust"),
        "matched_cnn": Method(decoder="matched"),
    }
    m["B2"] = Method(protos=1, ema=True)
    for n in (2, 4, 8):
        m[f"B3_M{n}"] = Method(protos=n, ema=True)
    m["B4"] = replace(m["B3_M4"], contrast=True)
    m["B5"] = replace(m["B4"], graph="learned")
    m["B6"] = replace(m["B5"], presence=True)
    m["B7"] = b = replace(m["B6"], uncertainty=True)
    for key, attrs in dict(
        B8=dict(vq="continuous"),
        B9=dict(vq="hybrid"),
        B10_text=dict(text=True),
        B10_point=dict(prompt=True),
        B12_eq=dict(equiv=True),
        B12_mv=dict(multiview=True),
        B13=dict(frequency=3),
        deform=dict(equiv=True, deform=True),
        random_edges=dict(graph="random"),
        matched_mlp=dict(graph="mlp"),
    ).items():
        m[key] = replace(b, **attrs)
    for i, name in enumerate(FILTERS):
        m[name] = replace(b, frequency=i, kd=2, vision=c.backbone)
    for i, name in enumerate(KDS[:7]):
        m[name] = replace(b, frequency=3, kd=i, vision=c.backbone)
    for extra in ("cwd", "mgd"):
        m["KD7_" + extra] = replace(m["KD6"], extra=extra)
    m["KD7_vq"] = replace(m["KD6"], vq="hybrid")
    for v in BACKBONES:
        m[v] = replace(m["KD2"], vision=v)
    m["full"] = a = replace(
        b,
        protos=c.parts,
        vq="hybrid",
        frequency=4,
        kd=6,
        vision=c.backbone,
        text=c.clip,
        prompt=c.prompt,
        equiv=c.equivariant,
        multiview=c.multiview,
        stage=c.curriculum,
    )
    changes = [
        dict(protos=0, ema=False, contrast=False),
        dict(graph="off"),
        dict(kd=0, frequency=3),
        dict(vq="off"),
        dict(frequency=0),
        dict(text=False),
        dict(vision="cnn"),
        dict(protos=1),
        dict(graph="overlap"),
        dict(overlap=False),
        dict(contrast=False),
        dict(ema=False),
        dict(equiv=False),
        dict(multiview=False),
        dict(prompt=False),
        dict(uncertainty=False),
        dict(presence=False),
    ]
    for n, v in zip(REMOVALS, changes, strict=True):
        m[n] = replace(a, **v)
    return m


def experiment_plan(c):
    from .multi_config import csvout

    m = methods(c)
    plan = []
    unique = {}
    for name in dict.fromkeys(["full", *ALL_STUDIES, *c.variants]):
        a = m[name]
        requested = name == "full" or name in c.variants
        alias = unique.get(a)
        if requested and not alias:
            unique[a] = name
        plan.append(
            {"name": name, "requested": requested, "reuse": alias or "", **asdict(a)}
        )
    csvout(c.report / "experiment_plan.csv", plan)
    atomic_json(
        c.report / "generative_comparisons.json",
        {
            "diffusion": "bounded residual DDIM on full",
            "latent": "conditional VQ latent DDPM on full",
            "B11": "conditional VQ latent DDPM on B9",
        },
    )
    return plan
