import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from refinement import RefinementAdapter, geometry_score, select, patch_inputs


class TestAllocation(unittest.TestCase):
    def test_partition_including_ties(self):
        scene = {"hr": torch.empty(0), "detail": torch.arange(864).reshape(6, 9, 16) // 5}
        groups = [select("q" + str(i), scene) for i in range(1, 5)]
        self.assertEqual([len(g) for g in groups], [216] * 4)
        self.assertEqual(torch.cat(groups).unique().numel(), 864)
        self.assertTrue(torch.equal(groups[-1], select("detail", scene)))
        self.assertTrue(torch.equal(select("random", scene, 2), select("random", scene, 2)))
        self.assertEqual(len(select("full", scene)), 864)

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
