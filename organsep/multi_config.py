"""Experiment schema, immutable run identity and atomic small outputs."""

import csv
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from .checkpoint import atomic_json


# Mask names from TotalSegmentator v2 task 'total'. Our internal order is by
# anatomical group, not the integer label order of a TotalSegmentator NIfTI.
def sides(*items):
    return [f"{n}_{side}" for n in items for side in ("left", "right")]


FAMILIES = {
    "digestive": "liver gallbladder stomach pancreas esophagus small_bowel duodenum colon".split(),
    "spleen": ["spleen"],
    "urinary": sides("kidney", "kidney_cyst") + ["urinary_bladder", "prostate"],
    "endocrine": sides("adrenal_gland") + ["thyroid_gland"],
    "respiratory": sides("lung_upper_lobe", "lung_lower_lobe")
    + ["lung_middle_lobe_right", "trachea"],
    "cardiovascular": "heart aorta pulmonary_vein brachiocephalic_trunk atrial_appendage_left superior_vena_cava inferior_vena_cava portal_vein_and_splenic_vein".split()
    + sides(
        "subclavian_artery",
        "common_carotid_artery",
        "brachiocephalic_vein",
        "iliac_artery",
        "iliac_vena",
    ),
    "nervous": ["brain", "spinal_cord"],
    "spine": [
        f"vertebrae_{letter}{i}"
        for letter, n in (("C", 7), ("T", 12), ("L", 5), ("S", 1))
        for i in range(1, n + 1)
    ]
    + ["sacrum"],
    "thorax": [f"rib_{side}_{i}" for side in ("left", "right") for i in range(1, 13)]
    + ["sternum", "costal_cartilages"],
    "bones": sides("humerus", "scapula", "clavicula", "femur", "hip") + ["skull"],
    "muscles": sides(
        "gluteus_maximus",
        "gluteus_medius",
        "gluteus_minimus",
        "autochthon",
        "iliopsoas",
    ),
}
ALL = sum(FAMILIES.values(), [])
assert len(ALL) == len(set(ALL)) == 117
CORE = [
    "heart",
    *FAMILIES["respiratory"][:5],
    "liver",
    *sides("kidney"),
    "spleen",
    "stomach",
    "pancreas",
    "aorta",
    "trachea",
    "esophagus",
    "gallbladder",
    "inferior_vena_cava",
    "urinary_bladder",
]
LOBES = [n for n in ALL if n.startswith("lung_")]
PRESETS = {"all117": ALL, "core18": CORE, "proposal4": ["heart", "lungs", "liver"]}
GROUP = {name: i for i, names in enumerate(FAMILIES.values()) for name in names}
GROUP["residual"] = len(FAMILIES)
GROUP["lungs"] = GROUP[LOBES[0]]
DEFAULTS = dict(
    perceptual="features",
    semantic_npz="",
    balance_kd=True,
    contrast_samples=12,
    hard_negatives=24,
    temperature=0.12,
    momentum=0.95,
    min_ray=1.0e-4,
    teacher_axis=96,
    prompt=True,
    equivariant=True,
    multiview=True,
    curriculum=True,
    latent=True,
    renderer="torch",
    reserve_calibration=True,
    gate_tv=0.002,
    domain_map="",
    restrict_border=False,
    volume_side=10,
    profile_sizes=[256, 512, 1024],
    ensemble_runs=[],
    preset="all117",
    expected=102,
    strict_masks=True,
    patient_map="",
    absent_csv="",
    seed=42,
    split_seed=42,
    max_axis=192,
    size=256,
    samples=256,
    angles=[0, 15, -15, 30, -30, 45, -45, 90],
    unseen=[60, -60],
    geometry="cone",
    chunk=1024,
    cache_gb=12,
    width=24,
    patch=64,
    patches=4,
    teacher_epochs=10,
    student_epochs=20,
    diffusion_epochs=15,
    backbone="cnn",
    clip=False,
    vision_revision=None,
    clip_revision=None,
    parts=4,
    codes=64,
    train_noise_steps=100,
    reverse_steps=20,
    refine_mix=0.25,
    batch=1,
    lr=0.0005,
    save_steps=1,
    archive_steps=False,
    threads=2,
    device="auto",
    variants=[
        "baseline",
        "no_proto",
        "no_graph",
        "no_kd",
        "no_vq",
        "no_frequency",
        "no_clip",
    ],
    bootstrap=1000,
    preview_labels=[
        "heart",
        "lung_upper_lobe_left",
        "lung_upper_lobe_right",
        "liver",
        "kidney_left",
        "residual",
    ],
)
from .multi_plan import ALL_STUDIES

VARIANTS = set(ALL_STUDIES + ["full", "baseline"])


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


def csvout(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def config(raw):
    unknown = set(raw) - set(DEFAULTS) - {"raw", "run", "local"}
    if unknown:
        raise ValueError(f"Unknown settings {sorted(unknown)}")
    values = {**DEFAULTS, **raw}
    c = SimpleNamespace(**values)
    c.run = Path(c.run).resolve()
    c.raw = Path(c.raw).resolve()
    c.local = Path(c.local).resolve()
    if (
        c.raw == c.run
        or c.raw in c.run.parents
        or c.raw == c.local
        or c.raw in c.local.parents
    ):
        raise ValueError("Keep run and local cache outside raw data")
    c.names = PRESETS[c.preset] + ["residual"]
    c.k = len(c.names)
    c.device = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if c.device == "auto"
        else c.device
    )
    if (
        c.renderer not in ("torch", "diffdrr")
        or c.volume_side < 4
        or c.teacher_axis < 8
        or min(c.hard_negatives, c.contrast_samples) < 1
        or not 0 <= c.momentum < 1
        or c.temperature <= 0
    ):
        raise ValueError("Invalid study settings")
    if c.patch < 8:
        raise ValueError("Patch must be at least 8")
    if (
        c.size % 16
        or c.size < 32
        or c.patch % 2
        or c.width % 4
        or c.parts not in (1, 2, 4, 8)
        or c.max_axis < 16
    ):
        raise ValueError(
            "Use size >=32 divisible by 16, even patch size, width divisible by 4 and 1/2/4/8 prototypes"
        )
    if (
        not c.angles
        or not c.unseen
        or len(set(a % 360 for a in c.angles + c.unseen)) != len(c.angles + c.unseen)
    ):
        raise ValueError("Require distinct training and held-out angles")
    if c.geometry not in ("cone", "parallel") or c.backbone not in (
        "cnn",
        "rad-dino",
        "dinov3",
        "convnext",
    ):
        raise ValueError("Unknown geometry or backbone")
    if (
        min(
            c.patch,
            c.width,
            c.batch,
            c.patches,
            c.chunk,
            c.save_steps,
            c.student_epochs,
            c.teacher_epochs,
            c.diffusion_epochs,
            c.bootstrap,
        )
        < 1
        or c.samples < 2
        or c.codes < 2
        or c.expected < 5
    ):
        raise ValueError("Invalid size, step or epoch count")
    if not 0 < c.refine_mix <= 1 or not 2 <= c.reverse_steps <= c.train_noise_steps:
        raise ValueError("Invalid diffusion settings")
    if set(c.variants) - VARIANTS or "full" in c.variants:
        raise ValueError("Invalid ablation")
    c.run.mkdir(parents=True, exist_ok=True)
    c.local.mkdir(parents=True, exist_ok=True)
    c.data = c.run / "dataset"
    c.report = c.run / "results"
    c.ck = c.run / "checkpoints"
    c.data.mkdir(exist_ok=True)
    c.report.mkdir(exist_ok=True)
    src = Path(__file__).parent
    files = (
        list(src.glob("multi_*.py"))
        + [
            src / f"{n}.py"
            for n in (
                "checkpoint",
                "geometry",
                "models",
                "data",
                "research",
                "extensions",
            )
        ]
        + [src.parent / "run_multi.py"]
    )
    c.version = digest({p.name: sha(p) for p in files})
    # Input identity is checked by the preparation manifest, never by test labels.
    c.spec = {
        k: v
        for k, v in values.items()
        if k
        not in (
            "local",
            "run",
            "raw",
            "device",
            "threads",
            "cache_gb",
            "save_steps",
            "archive_steps",
            "variants",
            "preview_labels",
            "bootstrap",
            "ensemble_runs",
            "profile_sizes",
            "domain_map",
            "patient_map",
            "absent_csv",
            "strict_masks",
        )
    }
    if c.semantic_npz:
        c.spec["semantic_npz"] = sha(Path(c.semantic_npz))
    c.spec.update(version=c.version, names=c.names)
    signature = c.run / "protocol.json"
    if signature.exists() and read(signature) != c.spec:
        raise RuntimeError(
            "Different source code or protocol. Use a new run directory to keep results separate."
        )
    if not signature.exists():
        atomic_json(signature, c.spec)
    torch.set_num_threads(c.threads)
    return c
