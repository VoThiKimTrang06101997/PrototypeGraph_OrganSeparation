import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from organsep.branch_views import code_stats
from organsep.organ_guide import explorer, focus_names, point, positions, svg_shape
from organsep.support_study import choose, score


class InspectionTests(unittest.TestCase):
    def test_ring_is_on_mask_and_not_in_a_hole(self):
        a = np.zeros((50, 50), bool)
        a[2:21, 2:21] = 1
        a[4:18, 4:18] = 0
        a[44:46, 44:46] = 1
        x, y = point(a)
        self.assertTrue(a[y, x])
        self.assertLess(x, 21)
        self.assertIsNone(point(a & False))
        self.assertEqual(svg_shape(a)["path"].count("M"), 3)

    def test_display_slots(self):
        a = np.eye(12, dtype=bool)
        slots = positions([a, a, a, a])
        self.assertEqual(len({(s, y) for _, _, s, y in slots}), 4)
        with self.assertRaises(ValueError):
            positions([a] * 5)
        self.assertEqual(
            focus_names(["liver", "heart", "residual"], [1, 1, 1], [], 1), ["heart"]
        )
        with self.assertRaises(ValueError):
            focus_names(["heart", "residual"], [1, 1], ["bad"])

    def test_codebook(self):
        counts, stats = code_stats(np.array([[0, 1], [1, 0]]), 4)
        self.assertEqual(stats["active"], 2)
        self.assertAlmostEqual(stats["perplexity"], 2)
        self.assertEqual(counts.tolist(), [2, 2, 0, 0])
        with self.assertRaises(ValueError):
            code_stats(np.array([[4]]), 4)

    def test_calibration_uses_validation_only(self):
        row = dict(
            split="val", precision=0.6, recall=0.9, count_mae=2, dice=0.4, threshold=0.5
        )
        new = {**row, "dice": 0.5, "threshold": 0.8}
        self.assertEqual(choose([row, new])["threshold"], 0.8)
        self.assertEqual(choose([row, {**new, "recall": 0.3}])["threshold"], 0.5)
        with self.assertRaises(ValueError):
            choose([row, {**new, "split": "test"}])

    def test_overlap_keeps_all_valid_channels(self):
        p = torch.zeros(1, 5, 3, 4)
        p[:, 0:2, 0, 0] = 1
        p[:, 2:] = 1
        b = dict(valid=torch.tensor([[True, True, False, True, True]]), y=p.clone())
        r = score(b, p, torch.tensor([1, 1, 1, 0, 1], dtype=torch.bool), 0.5)
        self.assertAlmostEqual(r["dice"], 1)
        self.assertAlmostEqual(r["predicted_mean_count"], 2 / 12)

    def test_standalone_html(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "outline.html"
            a = np.eye(10).astype(bool)
            explorer(p, a, ["heart"], [a], [~a], ["heart"], "demo", "view", [])
            html = p.read_text()
            self.assertIn("data:image/png;base64,", html)
            self.assertNotIn("___DATA___", html)
            self.assertNotIn("<script src=", html)


if __name__ == "__main__":
    unittest.main()
