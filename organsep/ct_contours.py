"""Reference CT geometry. Arrays are stored in increasing S, A, R order (Z, Y, X)."""

from pathlib import Path

import numpy as np
from scipy.ndimage import find_objects
from tqdm.auto import tqdm

from .multi_config import LOBES, read
from .multi_data import verified


class CT:
    def __init__(self, hu, spacing_zyx, names, mode, status):
        self.hu = hu
        self.spacing = np.asarray(spacing_zyx, float)
        self.names = names
        self.mode = mode
        self.status = list(status)
        self.box = {}
        self.masks = {}
        self.voxels = {}
        self.peak = {}
        self.multiple = {}
        self.coverage = [np.zeros(n, int) for n in hu.shape]
        if (
            hu.ndim != 3
            or not np.isfinite(hu).all()
            or self.spacing.shape != (3,)
            or not np.all(np.isfinite(self.spacing) & (self.spacing > 0))
        ):
            raise ValueError("Invalid CT volume or voxel spacing")

    def add(self, j, box, m):
        if j == len(self.names) - 1 or not m.any():
            return
        self.box[j] = box
        self.masks[j] = m
        self.voxels[j] = int(m.sum())
        peaks = []
        for d, s in enumerate(box):
            counts = m.sum(axis=tuple(a for a in range(3) if a != d))
            peaks.append(int(counts.argmax()) + s.start)
            self.coverage[d][s] += counts > 0
        self.peak[j] = peaks

    def plane(self, d, i, j=None):
        """Unflipped CT and masks in the requested plane. RL/AP conventions are added by the viewer."""
        frame = self.hu.take(i, axis=d)
        masks = {}
        for k in self.masks if j is None else [j]:
            box = self.box[k]
            if not box[d].start <= i < box[d].stop:
                continue
            crop = self.masks[k].take(i - box[d].start, axis=d)
            if crop.any():
                m = np.zeros(frame.shape, bool)
                m[box[:d] + box[d + 1 :]] = crop
                masks[k] = m
        return frame, masks

    def best(self, d):
        a = self.coverage[d]
        ii = np.flatnonzero(a == a.max())
        return int(ii[np.argmin(abs(ii - len(a) / 2))])

    def rows(self, enabled):
        for i, n in enumerate(self.names[:-1]):
            z, y, x = self.peak.get(i, (None,) * 3)
            yield dict(
                index=i,
                label=n,
                trained=bool(enabled[i]),
                ct_status=self.status[i],
                visible_voxels=self.voxels.get(i, 0),
                shared_native_voxels=self.multiple.get(i),
                axial_z=z,
                coronal_y=y,
                sagittal_x=x,
            )


def processed(run, sid, names):
    p = Path(run) / "dataset" / "volumes" / (sid + ".npz")
    meta = p.with_suffix(".json")
    if not verified(p, meta):
        raise IOError(
            f"Missing or corrupt CT cache {p}. Restore it or rerun prepare with the frozen input."
        )
    with np.load(p, allow_pickle=False) as f:
        ids = f["labels"]
        ct = CT(f["hu"], f["spacing"][::-1], names, "Prepared CT", read(meta)["status"])
        ct.ids, ct.valid = ids, f["valid"].astype(bool)
    if ids.shape != ct.hu.shape or ids.min() < 0 or ids.max() >= len(names):
        raise ValueError("CT grid and labels are incompatible")
    # Channel zero is a named organ, while K-1 is residual.
    for j, b in enumerate(
        find_objects(ids.astype(np.int16) + 1, max_label=len(names) - 1)
    ):
        if b is not None:
            ct.add(j, b, ids[b] == j)
    return ct


def find_native(root, sid):
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError("Native contours need the extracted dataset directory")
    for p in [root / sid, root]:
        if p.name == sid and (p / "ct.nii.gz").is_file():
            return p
    matches = [
        p.parent
        for p in root.rglob("ct.nii.gz")
        if p.parent.name == sid and "__MACOSX" not in p.parts
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one extracted CT for {sid}, found {len(matches)}")
    return matches[0]


def native(folder, names):
    """Retain original overlapping labels. Never derive a 3D prediction from one radiograph."""
    import nibabel as nib
    from nibabel.processing import resample_from_to

    folder = Path(folder)
    im = nib.as_closest_canonical(nib.load(str(folder / "ct.nii.gz")))
    if nib.aff2axcodes(im.affine) != ("R", "A", "S"):
        raise ValueError("Could not orient the reference CT")
    ct = CT(
        im.get_fdata(dtype=np.float32).transpose(2, 1, 0),
        im.header.get_zooms()[:3][::-1],
        names,
        "Native CT",
        ["missing"] * (len(names) - 1),
    )
    count = np.zeros(ct.hu.shape, np.uint8)
    for j, n in enumerate(tqdm(names[:-1], desc="Align native masks", unit="label")):
        paths = [
            folder / "segmentations" / (v + ".nii.gz")
            for v in (LOBES if n == "lungs" else [n])
        ]
        if not all(p.is_file() for p in paths):
            continue
        merged = None
        for p in paths:
            v = nib.as_closest_canonical(nib.load(str(p)))
            if v.shape != im.shape or not np.allclose(
                v.affine, im.affine, rtol=1e-5, atol=1e-3
            ):
                v = resample_from_to(v, (im.shape, im.affine), order=0, cval=0)
            arr = np.asanyarray(v.dataobj)
            if arr.ndim != 3 or not np.isfinite(arr).all():
                raise ValueError(f"Invalid mask {n}")
            m = (arr > 0).transpose(2, 1, 0)
            if merged is None:
                merged = m
            else:
                merged |= m
        ct.status[j] = "empty"
        if not merged.any():
            continue
        b = find_objects(merged, max_label=1)[0]
        ct.add(j, b, merged[b].copy())
        count[b] += ct.masks[j]
        ct.status[j] = "visible"
    for j, b in ct.box.items():
        ct.multiple[j] = int(((count[b] > 1) & ct.masks[j]).sum())
    if not ct.box:
        raise ValueError(f"No nonempty reference masks under {folder}")
    return ct
