import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
import torch

from organsep.contour_metrics import analyse, boundary, pair_table, scores
from organsep.contour_refiner import (
    ContourHead,
    accepts,
    check_groups,
    grouped,
    objective,
)
from organsep.ct_contours import native


class ContourTests(unittest.TestCase):
    def test_multilabel_and_residual(self):
        names = ["a", "b", "disabled", "unknown", "residual"]
        y = np.zeros((5, 8, 8), np.float32)
        y[0, 2:6, 2:6] = 1
        y[1, 4:, 4:] = 1
        y[2:] = 1
        p = (y > 0).astype(float)
        p[1, 5, 5] = 0
        data = analyse(names, [1, 1, 0, 1, 1], y.sum(0), y, y, p, [1, 1, 1, 0, 1])
        self.assertEqual(len(data["rows"]), 2)
        self.assertEqual(int(data["true_count"].max()), 2)
        self.assertEqual(pair_table(names, data)[0]["ref_pixels"], 4)
        self.assertEqual(pair_table(names, data)[0]["tp"], 3)
        self.assertAlmostEqual(data["summary"]["overlap_dice"], 6 / 7)
        self.assertEqual(data["summary"]["layer_dice"], 1)
        self.assertLess(data["summary"]["dice"], 1)
        with self.assertRaises(ValueError):
            analyse(names, [1] * 5, y.sum(0) + 0.1, y, y, p, [1] * 5)

    def test_empty_scores_and_boundary(self):
        g = np.zeros((12, 12), bool)
        self.assertIsNone(scores(g, g)["dice"])
        self.assertIsNone(boundary(g, g)["boundary_f1_2px"])
        g[2:6, 3:5] = 1
        self.assertEqual(boundary(g, g)["hd95_px"], 0)
        self.assertEqual(boundary(g, np.roll(g, 1, axis=1))["boundary_f1_2px"], 1)
        self.assertEqual(boundary(g, np.zeros_like(g))["boundary_f1_2px"], 0)
        self.assertIsNone(boundary(g, np.zeros_like(g))["hd95_px"])

    def test_native_masks_affine_and_shared_voxels(self):
        with TemporaryDirectory() as directory:
            d = Path(directory)
            (d / "segmentations").mkdir()
            v = np.zeros((8, 9, 11), np.float32)
            af = np.diag([1.0, 1.0, 3.0, 1.0])
            v[4:6, 3:6, 1:5] = 1
            nib.save(nib.Nifti1Image(v, af), d / "ct.nii.gz")
            nib.save(nib.Nifti1Image(v, af), d / "segmentations/a.nii.gz")
            # Same anatomy in a grid with reversed LR storage.
            af2 = af.copy()
            af2[0, 0], af2[0, 3] = -1, 7
            nib.save(nib.Nifti1Image(v[::-1], af2), d / "segmentations/b.nii.gz")
            ct = native(d, ["a", "b", "missing", "residual"])
            self.assertEqual(ct.hu.shape, (11, 9, 8))
            self.assertEqual(ct.multiple[1], 24)
            self.assertEqual(ct.peak[1], [1, 3, 4])
            frame, masks = ct.plane(0, 1)
            self.assertTrue(np.array_equal(frame, masks[0]))
            self.assertTrue(np.array_equal(masks[1], masks[0]))
            self.assertEqual(ct.status[2], "missing")

    def test_head_identity_gradient_conservation(self):
        k = 6
        h = ContourHead(8, k)
        x = torch.rand(1, 1, 32, 32)
        alive = torch.tensor([[1, 0, 1, 1, 1, 1]], dtype=torch.bool)
        f = torch.rand(1, k, 32, 32) * alive[:, :, None, None]
        f = f / f.sum(1, keepdim=True)
        o = dict(
            frac=f,
            support=torch.randn_like(f),
            alive=alive,
            features=torch.randn(1, 8, 8, 8),
        )
        z = h(x, o)
        self.assertTrue(torch.allclose(z["layers"], x * f, atol=1e-6))
        self.assertTrue(torch.equal(z["support"], o["support"]))
        loss, _ = objective(z, dict(y=x * f, valid=alive))
        loss.backward()
        self.assertTrue(torch.isfinite(h.update[-1].weight.grad).all())
        with torch.no_grad():
            h.update[-1].weight.normal_()
        z = h(x, o)["layers"]
        self.assertTrue(torch.allclose(z.sum(1, keepdim=True), x, atol=1e-6))
        self.assertTrue((z >= 0).all())
        self.assertEqual(z[:, 1].abs().sum(), 0)

    def test_ct_teacher_tile_boundaries(self):
        from organsep.contour_teacher import tiled

        class Threshold(torch.nn.Module):
            def forward(self, x):
                return torch.cat([x, 3 * torch.ones_like(x), -x], dim=1), x

        hu = np.random.default_rng(2).normal(size=(15, 19, 9)).astype(np.float32)
        seg = tiled(Threshold(), hu, 8, "cpu", [True, False, True])
        self.assertTrue(np.array_equal(seg, np.where(hu > 0, 0, 2)))

    def test_selection_and_grouping(self):
        b = dict(dice=0.5, fg_mae=0.2, overlap_fg_mae=0.3)
        self.assertFalse(accepts(b, {**b, "dice": 0.55, "overlap_fg_mae": 0.31}))
        self.assertFalse(accepts(b, b))
        self.assertTrue(accepts(b, {**b, "dice": 0.55}))
        rows = [dict(group="long", v=1)] * 4 + [dict(group="short", v=0)]
        self.assertEqual(grouped(rows, ["v"])[1]["v"], 0.5)
        with self.assertRaises(ValueError):
            check_groups(
                {
                    "cases": {
                        "a": {"group": "x", "split": "train"},
                        "b": {"group": "x", "split": "test"},
                    }
                }
            )


if __name__ == "__main__":
    unittest.main()
