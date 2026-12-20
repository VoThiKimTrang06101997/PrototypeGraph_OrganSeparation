"""Regression checks use artificial CT masks and no downloaded model weights."""

import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from organsep.geometry import project
from organsep.multi_auxiliary import user_prompts
from organsep.multi_benchmark import external_case, homography
from organsep.multi_calibration import binned_diagnostics
from organsep.multi_config import config, read
from organsep.multi_data import manifest, prepare, sparse_project, split_cases, volume
from organsep.multi_losses import student_loss
from organsep.multi_model import MultiStudent
from organsep.multi_objectives import info_nce
from organsep.multi_plan import methods
from test_multi import fixture


class Studies(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.c = config(
            dict(
                run=str(self.root / "study"),
                raw=str(self.root / "x"),
                local=str(self.root / "local"),
                preset="proposal4",
                width=8,
                size=32,
                patch=16,
                volume_side=5,
                samples=20,
                codes=8,
                device="cpu",
            )
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_weighted_ray_projection(self):
        torch.manual_seed(5)
        c = self.c
        mu = torch.rand(10, 11, 12) * 0.025
        lab = torch.randint(4, mu.shape)
        attrs = torch.rand(3, *mu.shape)
        for geom in ["parallel", "cone"]:
            c.geometry = geom
            mass, weighted = sparse_project(mu, lab, [2.0, 3.0, 1.0], 30, c, attrs)
            for j in range(c.k):
                ref = project(
                    attrs * (mu * (lab == j)),
                    [2.0, 3.0, 1.0],
                    30,
                    c.size,
                    c.samples,
                    geom,
                )
                torch.testing.assert_close(weighted[j], ref, rtol=1e-4, atol=1e-5)
            self.assertGreater(float(mass.sum()), 0)

    def test_ablation_losses(self):
        torch.manual_seed(29)
        c = self.c
        gt = torch.rand(2, c.k, c.size, c.size)
        gt[gt < 0.76] = 0
        mass = F.avg_pool2d(gt, 4)
        b = dict(
            x=gt.sum(1, keepdim=True),
            y=gt,
            valid=torch.ones(2, c.k, dtype=torch.bool),
            angle=torch.zeros(2),
            depth=torch.rand_like(mass),
            tokens=torch.randn(2, c.k, c.width),
            contact=torch.rand(2, c.k, c.k),
            ray=torch.randn(2, c.k, 8, 8, c.width),
            mass=mass,
        )
        pair = {**b, "angle": torch.ones(2) * 30, "extent": torch.ones(2, 3) * 64}
        for name, a in methods(c).items():
            if a.vision != "cnn" or a.text:
                continue
            with self.subTest(method=name):
                net = MultiStudent(c, [True] * c.k, name)
                o = net(b["x"])
                total, logs = student_loss(c, net, o, b, 1.0, pair)
                self.assertTrue(torch.isfinite(total), name)
                total.backward()
                self.assertTrue(
                    all(
                        torch.isfinite(p.grad).all()
                        for p in net.parameters()
                        if p.grad is not None
                    ),
                    name,
                )
                if a.decoder not in ("direct", "robust"):
                    torch.testing.assert_close(o["layers"].sum(1, keepdim=True), b["x"])
                if a.kd >= 4 and a.protos:
                    self.assertIn("kd_part_kl", logs)
                if a.frequency == 4:
                    self.assertIn("kd_filter_kd", logs)
                if a.frequency:
                    torch.testing.assert_close(o["gates"].sum(2), torch.ones_like(mass))
                if a.protos and a.ema:
                    self.assertGreater(net.bank.hits.sum(), 0)
                if a.extra:
                    self.assertIn("kd_" + a.extra, logs)

    def test_same_ray_is_never_a_negative(self):
        feats = torch.eye(2)
        for mode in [True, False]:
            self.assertAlmostEqual(
                float(
                    info_nce(
                        feats,
                        feats,
                        torch.tensor([0, 1]),
                        torch.tensor([3, 3]),
                        self.c,
                        mode,
                    )
                ),
                0.0,
            )

    def test_user_prompt_and_teacher_independence(self):
        c = self.c
        x = torch.rand(1, 1, 32, 32)
        net = MultiStudent(c, [True] * 4).eval()
        heat, flags = user_prompts(
            c,
            {
                "absent": ["liver"],
                "prompts": [
                    {"label": "heart", "point": [8, 9]},
                    {"label": "lungs", "box": [2, 2, 12, 19]},
                ],
            },
            x,
        )
        with torch.inference_mode():
            o = net(x, heat, flags)
            self.assertEqual(o["layers"][:, 2].abs().sum(), 0)
            torch.testing.assert_close(o["layers"].sum(1, keepdim=True), x)
            self.assertTrue(torch.all(net.bank.hits == 0))
            self.assertTrue(torch.all(net.teacher_bank.hits == 0))

    def test_merged_lungs_and_partial_transfer(self):
        c = config({**fixture(self.root), "preset": "proposal4"})
        prepare(c)
        self.assertEqual(manifest(c)["labels"], ["heart", "lungs", "liver", "residual"])
        v = volume(c, "s0002")
        self.assertEqual(int((v["labels"] == 1).sum()), 180)
        path = self.root / "seg.nii.gz"
        nib.save(
            nib.Nifti1Image(
                np.where(
                    v["labels"].T == 1, 3, np.where(v["labels"].T == 2, 1, 0)
                ).astype("uint8"),
                np.diag([2.0, 2.0, 2.0, 1.0]),
            ),
            path,
        )
        ids, render = external_case(
            c,
            dict(
                dataset="CT-ORG",
                modality="CT",
                ct=str(self.root / "raw/s0002/ct.nii.gz"),
                label=str(path),
            ),
        )
        self.assertEqual(set(ids), {"lungs", "liver", "unresolved"})
        self.assertEqual(render(0).shape[0], 3)
        self.assertIn(0, ids["unresolved"])

    def test_planar_correspondences(self):
        path = self.root / "pts.csv"
        path.write_text(
            "x,y,u,v\n0,0,1,3\n0,5,1,8\n5,5,6,8\n5,0,6,3\n2,3,3,6\n1,3,2,6\n2,2,20,30\n"
        )
        homography(self.c, path)
        d = read(self.c.report / "homography.json")
        self.assertLess(d["median_inlier_px"], 1e-6)
        self.assertFalse(d["inliers"][-1])

    def test_metrics(self):
        h = np.array([[2, 2], [0, 2], [0, 2], [0, 0]], float)
        r = binned_diagnostics(h)
        self.assertEqual(r["auroc"], 1.0)
        self.assertEqual(r["auprc"], 1.0)
        self.assertEqual(r["ece"], 0.0)
        groups = split_cases(self.c, list("abcdefghijklmno"), {"a": "b"})
        self.assertEqual(groups["a"], groups["b"])


if __name__ == "__main__":
    unittest.main()
