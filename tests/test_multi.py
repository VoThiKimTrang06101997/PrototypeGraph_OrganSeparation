"""Run from repository root with python -m unittest discover -s tests -p test_multi.py."""

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import torch
from organsep.geometry import project
from organsep.multi_config import ALL, config, read
from organsep.multi_data import (
    getview,
    manifest,
    prepare,
    records,
    render,
    sparse_project,
)
from organsep.multi_model import MultiStudent, ResidualDiffusion
from organsep.multi_train import cache_teacher, train


def fixture(root, n=7):
    """Every label appears. One unverified empty and one omitted file are intentional."""
    root = Path(root)
    raw = root / "raw"
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    shape = (24, 24, 24)
    a, b, d = np.indices(shape)
    for i in range(n):
        folder = raw / f"s{i:04d}"
        seg = folder / "segmentations"
        seg.mkdir(parents=True, exist_ok=True)
        hu = np.where(
            (a - 12) ** 2 + (b - 12) ** 2 + (d - 12) ** 2 < 120, 100 + i, -950
        ).astype("int16")
        nib.save(nib.Nifti1Image(hu, affine), folder / "ct.nii.gz")
        for j, name in enumerate(ALL):
            if i == 0 and name == "pancreas":
                continue
            mask = np.zeros(shape, "uint8")
            x, y, z = (j % 6) * 3 + 1, ((j // 6) % 5) * 4 + 1, (j // 30) * 5 + 1
            if i != 1 or name != "liver":
                mask[x : x + 3, y : y + 3, z : z + 4] = 1
            if name == "heart":
                mask[0:2, 3:6, 4:8] = 1
            nib.save(nib.Nifti1Image(mask, affine), seg / (name + ".nii.gz"))
    (root / "patients.csv").write_text(
        "subject,patient\n" + "".join(f"s{i:04d},group{max(i, 1)}\n" for i in range(n))
    )
    cfg = dict(
        raw=str(raw),
        expected=n,
        patient_map=str(root / "patients.csv"),
        local=str(root / "local"),
        run=str(root / "run"),
        size=32,
        width=8,
        max_axis=32,
        samples=36,
        patch=16,
        patches=1,
        angles=[0, 30],
        unseen=[60],
        strict_masks=False,
        teacher_epochs=1,
        student_epochs=1,
        diffusion_epochs=1,
        reverse_steps=4,
        train_noise_steps=10,
        codes=8,
        device="cpu",
        bootstrap=50,
        variants=["baseline"],
        cache_gb=0.1,
    )
    (root / "cfg.json").write_text(json.dumps(cfg))
    return cfg


class Tests(unittest.TestCase):
    def test_sparse(self):
        torch.set_num_threads(2)
        mu = torch.rand(11, 14, 12) * 0.03
        labels = torch.randint(8, mu.shape)
        c = SimpleNamespace(size=32, samples=32, chunk=96, k=8)
        for geom in ("cone", "parallel"):
            c.geometry = geom
            for a in (0, -25, 90):
                y = sparse_project(mu, labels, [2.1, 2.6, 2.4], a, c)
                truth = project(
                    torch.stack([mu * (labels == j) for j in range(8)]),
                    [2.1, 2.6, 2.4],
                    a,
                    c.size,
                    c.samples,
                    geom,
                )
                torch.testing.assert_close(y, truth, rtol=1e-4, atol=1e-5)

    def test_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = fixture(root)
            zip_path = root / "tiny.zip"
            with zipfile.ZipFile(zip_path, "w") as f:
                for p in (root / "raw").rglob("*.nii.gz"):
                    f.write(p, p.relative_to(root))
            c = config({**cfg, "raw": str(zip_path)})
            prepare(c)
            prepare(c)
            self.assertEqual(len(manifest(c)["cases"]), 7)

    def test_models(self):
        with tempfile.TemporaryDirectory() as t:
            for preset in ("all117", "core18"):
                c = config(
                    dict(
                        raw="dummy",
                        run=t + "/" + preset,
                        local=t,
                        size=32,
                        width=8,
                        preset=preset,
                        reverse_steps=4,
                    )
                )
                x = torch.rand(2, 1, 32, 32)
                enabled = [True] * c.k
                enabled[0] = False
                for variant in [
                    "full",
                    "baseline",
                    "no_proto",
                    "no_graph",
                    "no_kd",
                    "no_vq",
                    "no_frequency",
                    "single_proto",
                    "no_cross",
                    "no_overlap",
                ]:
                    model = MultiStudent(c, enabled, variant)
                    with torch.no_grad():
                        o = model(x)
                        self.assertEqual(o["layers"].shape, (2, c.k, 32, 32))
                        self.assertEqual(o["layers"][:, 0].abs().sum().item(), 0)
                        torch.testing.assert_close(o["layers"].sum(1, keepdim=True), x)
                den = ResidualDiffusion(c, enabled)
                pred, _ = den.sample(x, o, 10)
                self.assertGreaterEqual(pred.min(), 0)
                torch.testing.assert_close(pred.sum(1, keepdim=True), x)

    def test_end_to_end(self):
        from organsep.multi_benchmark import audit, robustness
        from organsep.multi_calibration import calibrate
        from organsep.multi_eval import select_model, test
        from organsep.multi_visual import infer

        with tempfile.TemporaryDirectory() as tmp:
            cfg = fixture(Path(tmp))
            with self.assertRaises(RuntimeError):
                prepare(config({**cfg, "expected": 102, "run": tmp + "/bad"}))
            with self.assertRaises(RuntimeError):
                prepare(config({**cfg, "strict_masks": True, "run": tmp + "/bad2"}))
            c = config(cfg)
            prepare(c)
            m = manifest(c)
            self.assertEqual(m["cases"]["s0000"], m["cases"]["s0001"])
            self.assertEqual(m["unit"], "patient")
            m0 = read(c.data / "volumes/s0000.json")
            self.assertEqual(m0["status"][ALL.index("pancreas")], "missing")
            self.assertFalse(m0["valid"][-1])
            self.assertEqual(m0["status"][ALL.index("heart")], "border")
            self.assertEqual(
                read(c.data / "volumes/s0001.json")["status"][ALL.index("liver")],
                "empty",
            )
            render(c)
            for rec in records(c, "unseen"):
                self.assertNotIn(rec[2], c.angles)
                b = getview(c, rec)
                torch.testing.assert_close(
                    b["y"].sum(0), b["x"][0], atol=1e-4, rtol=1e-4
                )
            for stage in ("teacher", "student", "diffusion", "latent"):
                train(c, stage, stop_after=1)
                train(c, stage)
                if stage == "teacher":
                    cache_teacher(c)
                folder = c.ck / ("full" if stage == "student" else stage)
                self.assertTrue((folder / "best.pt").exists())
                self.assertEqual(read(folder / "progress.json")["epoch"], 1)
            # Compare uninterrupted and previous-checkpoint recovery at the tensor level.
            train(c, "student", "baseline")
            path = c.ck / "baseline"
            gold = torch.load(path / "best.pt", weights_only=True)["model"]
            path.rename(c.ck / "reference")
            train(c, "student", "baseline", stop_after=2)
            (path / "latest.pt").write_bytes(b"deliberate test corruption")
            train(c, "student", "baseline")
            new = torch.load(path / "best.pt", weights_only=True)["model"]
            self.assertTrue(all(torch.equal(gold[k], new[k]) for k in gold))
            select_model(c)
            audit(c)
            calibrate(c)
            robustness(c)
            test(c)
            infer(c, "val", 0, None)
            self.assertTrue((c.report / "selection.json").exists())


if __name__ == "__main__":
    unittest.main()
