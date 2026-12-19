import csv
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from metrics import psnr, reconstruction_loss, ssim
from report import STRATEGIES, TABLE2, aggregate, report
from train import sample_indices
from scene import atomic_save


def mock_scores():
    return [dict(index=i, method=m, seed=s, psnr=20 + i + s, ssim=.75, lpips=.3)
            for i in range(171) for m, s in STRATEGIES]


class TestTrainingAndReports(unittest.TestCase):
    def test_four_workers(self):
        shards = [list(range(rank, 171, 4)) for rank in range(4)]
        self.assertEqual(list(map(len, shards)), [43, 43, 43, 42])
        self.assertEqual(sorted(sum(shards, [])), list(range(171)))
        training = [idx for i in range(128) for idx in sample_indices(i, 4, 42)]
        self.assertEqual(sorted(training), list(range(512)))

    def test_metrics(self):
        x = torch.rand(1, 3, 20, 22, requires_grad=True)
        torch.testing.assert_close(ssim(x, x), torch.tensor(1.))
        torch.testing.assert_close(psnr(x, x + .1), torch.tensor(20.))
        loss = reconstruction_loss(x, x.detach().flip(3))
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum().item(), 0)

    def test_both_tables(self):
        rows = mock_scores()
        with self.assertRaises(ValueError):
            aggregate(rows[:-1] + [rows[0]], 171)
        table1, table2 = aggregate(rows, 171)
        self.assertEqual(table1[-1]["psnr"], table2[2]["psnr"])
        self.assertEqual(table2[1]["psnr"], table2[0]["psnr"] + 1)
        with tempfile.TemporaryDirectory() as folder:
            directory = report(folder, "test", rows=rows)
            with (directory / "table2.csv").open() as f:
                self.assertTrue(all(row["latency_ms"] == "" for row in csv.DictReader(f)))
            times = [dict(method=method, ms=20.) for method in TABLE2]
            report(folder, "test", latencies=times)
            with (directory / "table2.csv").open() as f:
                self.assertEqual([float(row["latency_ms"]) for row in csv.DictReader(f)], [20.] * 5)

    def test_cache_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.pt"
            values = {"means": torch.rand(4, 3), "name": "val_0000"}
            atomic_save(values, path)
            self.assertEqual(torch.load(path, weights_only=True)["name"], "val_0000")
            torch.testing.assert_close(torch.load(path, weights_only=True)["means"], values["means"])
