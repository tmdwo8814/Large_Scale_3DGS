import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from refinement import RefinementAdapter, geometry_score, local_topk, select, patch_inputs


class TestAllocation(unittest.TestCase):
    def assert_local_budget(self, chosen):
        self.assertEqual(chosen.numel(), 216)
        self.assertEqual(chosen.unique().numel(), 216)
        mask = torch.zeros(6, 9, 16, dtype=torch.int64)
        mask.flatten()[chosen] = 1
        for y in range(0, 9, 3):
            for x in range(0, 16, 4):
                counts = mask[:, y:y + 3, x:x + 4].sum((1, 2))
                self.assertEqual(counts.tolist(), [3] * 6)

    def test_local_topk_matches_independent_regions(self):
        scores = torch.arange(864).reshape(6, 9, 16) // 5
        for quartile in range(1, 5):
            expected = []
            for v in range(6):
                for y in range(0, 9, 3):
                    for x in range(0, 16, 4):
                        ids = [(v * 9 + r) * 16 + c for r in range(y, y + 3) for c in range(x, x + 4)]
                        ids.sort(key=lambda i: -scores.flatten()[i].item())
                        offset = (4 - quartile) * 3
                        expected.extend(ids[offset:offset + 3])
            self.assertEqual(local_topk(scores, quartile).tolist(), expected)
        with self.assertRaises(ValueError):
            local_topk(scores.flatten())
        with self.assertRaises(ValueError):
            local_topk(scores, 5)

    def test_geometry_weights_change_local_ranking(self):
        scene = dict(hr=torch.empty(0), detail=torch.ones(6, 9, 16), depth=None, K=None, w2c=None)
        scene["detail"][..., ::4] = 2
        scene["detail"][..., 3::4] = 1.5
        confidence = torch.ones_like(scene["detail"])
        confidence[..., ::4] = 0
        with patch("refinement.geometry_score", return_value=confidence):
            ours = select("ours", scene)
        detail = select("detail", scene)
        self.assert_local_budget(ours)
        self.assert_local_budget(detail)
        self.assertEqual(detail[:3].tolist(), [0, 16, 32])
        self.assertEqual(ours[:3].tolist(), [3, 19, 35])
        self.assertFalse(torch.isin(ours, detail).any())

    def test_random_local_budget_and_seed(self):
        scene = {"hr": torch.empty(0)}
        first = select("random", scene, 2)
        self.assert_local_budget(first)
        self.assertTrue(torch.equal(first, select("random", scene, 2)))
        self.assertFalse(torch.equal(first.sort().values, select("random", scene, 3).sort().values))
        self.assertIsNone(select("baseline", scene))
        self.assertTrue(torch.equal(select("full", scene), torch.arange(864)))

    def test_partition_including_ties(self):
        scene = {"hr": torch.empty(0), "detail": torch.arange(864).reshape(6, 9, 16) // 5}
        groups = [select("q" + str(i), scene) for i in range(1, 5)]
        for group in groups:
            self.assert_local_budget(group)
        self.assertEqual(torch.cat(groups).unique().numel(), 864)
        self.assertTrue(torch.equal(groups[-1], select("detail", scene)))

    def test_geometry(self):
        depth = torch.ones(6, 28, 28)
        k = torch.eye(3).repeat(6, 1, 1)
        cams = torch.eye(4).repeat(6, 1, 1)
        torch.testing.assert_close(geometry_score(depth, k, cams), torch.ones(6, 1, 1))
        depth[0] = 1.1
        torch.testing.assert_close(geometry_score(depth, k, cams).flatten(),
                                   torch.tensor([0., .8, .8, .8, .8, .8]))
        cams[0, 0, 3] = 80
        torch.testing.assert_close(geometry_score(depth, k, cams).flatten(),
                                   torch.tensor([0., 1., 1., 1., 1., 1.]))
        depth.zero_()
        self.assertEqual(geometry_score(depth, k, cams[:, :3]).sum().item(), 0.)

    def test_pixel_order(self):
        hr = torch.zeros(6, 504, 896, 3, dtype=torch.uint8)
        hr[5, -56:, -56:] = 255
        rgb, ids = patch_inputs(hr, torch.tensor([0, 863]))
        self.assertEqual((ids[0].item(), ids[-1].item()), (0, 677375))
        self.assertEqual((rgb[0].sum().item(), rgb[1].mean().item()), (0, 1))
        self.assertEqual(ids[28].item(), 448)

    def test_identity_gradients_and_isolation(self):
        torch.manual_seed(42)
        n = 2 * 28 * 28
        scene = {"hr": torch.randint(256, (1, 56, 112, 3), dtype=torch.uint8),
                 "opacities": torch.rand(n), "scales": torch.rand(n, 3),
                 "harmonics": torch.rand(n, 3, 9)}
        net = RefinementAdapter()
        selection = torch.tensor([1])
        out = net(scene, selection)
        for field, value in out.items():
            torch.testing.assert_close(value, scene[field], rtol=0, atol=0)
        sum(x.sum() for x in out.values()).backward()
        self.assertTrue((net.fuse[-1].bias.grad.abs() > 0).all())
        with torch.no_grad():
            net.fuse[-1].bias.fill_(0.1)
            out = net(scene, selection)
        for key, value in out.items():
            diff = (value - scene[key]).reshape(28, 56, -1).abs()
            self.assertEqual(diff[:, :28].sum().item(), 0.)
            self.assertGreater(diff[:, 28:].sum().item(), 0.)
        self.assertTrue((out["scales"] > 0).all())
        self.assertTrue(((out["opacities"] >= 0) & (out["opacities"] <= 1)).all())
