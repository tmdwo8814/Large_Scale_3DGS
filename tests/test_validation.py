import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from matrixcity import LR, intrinsics
from validation import accumulated_alpha, context_cameras, inspect_scene, summarize


class TestValidation(unittest.TestCase):
    def test_alpha_before_clipping(self):
        rgb = torch.tensor([0.8, 0.4, 0.1]).view(1, 3, 1, 1)
        opacity = torch.tensor([0., 0.5, 1.]).view(1, 1, 1, 3)
        torch.testing.assert_close(accumulated_alpha(rgb, rgb + 1 - opacity), opacity)

    def test_context_diagnostics(self):
        fov = np.pi / 4
        ctx = np.tile(np.eye(4), (6, 1, 1))
        ctx[:, 0, 3] = np.arange(6)
        ctx[:, 1, 3] = np.arange(6) % 2
        pred = ctx.copy()
        pred[:, :3, 3] = 2 * ctx[:, :3, 3] + [1, 2, 3]
        row = dict(context_dir="block", **{f"context_{i}": str(i) for i in range(6)})
        scene = dict(name="val_0000", K=torch.tensor(intrinsics(LR, fov)).float().repeat(6, 1, 1),
                     w2c=torch.tensor(np.linalg.inv(pred)[:, :3]).float(), residual=0.,
                     gt=torch.zeros(28, 28, 3, dtype=torch.uint8),
                     hr=torch.zeros(6, 28, 28, 3, dtype=torch.uint8),
                     depth=torch.ones(6, 252, 448) * 1000,
                     detail=torch.ones(6, 9, 16))
        rgb = torch.full((1, 3, 28, 28), 0.25)
        with patch("validation.read_cameras", return_value=(ctx, fov)), \
                patch("validation.render_raw", side_effect=[rgb, rgb + 0.5]), \
                patch("validation.render", return_value=rgb):
            views, aligned, k1, k2 = context_cameras(scene, row)
            torch.testing.assert_close(views, aligned)
            torch.testing.assert_close(k1[0], k2)
            stats = inspect_scene(scene, row)
        self.assertAlmostEqual(stats["alpha_corner"], 0.5)
        self.assertAlmostEqual(stats["rgb_bias"], 0.25)
        self.assertAlmostEqual(stats["ctx_pred_psnr"], stats["target_psnr"], places=4)

    def test_complete_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            rows = [dict(name=f"val_{i:04d}", test_value=i) for i in reversed(range(64))]
            summarize(rows, Path(folder))
            with (Path(folder) / "summary.csv").open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(float(row["mean"]), 31.5)
            self.assertEqual(float(row["val_0000"]), 0.)
            with self.assertRaises(ValueError):
                summarize(rows[:-1] + rows[:1], Path(folder))
