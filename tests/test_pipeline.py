import csv
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run
from evaluate import load_adapter
from metrics import psnr, reconstruction_loss, ssim
from refinement import RefinementAdapter
from report import STRATEGIES, TABLE2, aggregate, report
from train import sample_indices, train
from scene import ADAPTER_PROTOCOL, PROTOCOL, atomic_save


def mock_scores():
    return [dict(index=i, method=m, seed=s, psnr=20 + i + s, ssim=.75, lpips=.3)
            for i in range(171) for m, s in STRATEGIES]


class TestTrainingAndReports(unittest.TestCase):
    def test_cache_check(self):
        with tempfile.TemporaryDirectory() as folder, patch("scene.CACHE", Path(folder)), \
                patch.object(run, "NUM_SAMPLES", {"train": 1, "val": 1, "test": 1}):
            for split in run.NUM_SAMPLES:
                path = Path(folder) / split / f"{split}_0000.pt"
                path.parent.mkdir()
                path.write_bytes(b"sample")
            run.check_cache()
            path.write_bytes(b"")
            with self.assertRaisesRegex(FileNotFoundError, "test_0000.pt"):
                run.check_cache()
            path.rename(path.with_suffix(".part"))
            with self.assertRaisesRegex(FileNotFoundError, "test_0000.pt"):
                run.check_cache()

    def test_train_eval(self):
        with patch.object(sys, "argv", ["run.py", "train_eval"]):
            args = run.arguments()
        self.assertEqual((args.steps, args.val_every, args.seed), (3000, 250, 42))
        events = []
        with patch.object(run, "check_cache", side_effect=lambda: events.append("cache")), \
                patch("train.train", side_effect=lambda *a: events.append("train")) as train, \
                patch.object(run.dist, "barrier", side_effect=lambda: events.append("sync")), \
                patch("evaluate.evaluate", side_effect=lambda *a: events.append("evaluate")) as evaluate:
            run.run_training(args, rank=0, world=4)
            self.assertEqual(events, ["cache", "train", "sync", "evaluate"])
            eval_args, rank, world = evaluate.call_args.args
            self.assertEqual((eval_args.checkpoint, rank, world),
                             (run.OUTPUT / "checkpoints/best.pt", 0, 4))
            train.side_effect = RuntimeError("training failed")
            with self.assertRaisesRegex(RuntimeError, "training failed"):
                run.run_training(args, rank=0, world=4)
            evaluate.assert_called_once()

    def test_train_only(self):
        with patch.object(sys, "argv", ["run.py", "train"]), patch.object(run, "check_cache") as check, \
                patch("train.train") as train, patch("evaluate.evaluate") as evaluate:
            args = run.arguments()
            run.run_training(args, rank=0, world=1)
            train.assert_called_once_with(args, 0, 1)
            check.assert_not_called()
            evaluate.assert_not_called()

    def test_local_checkpoint_is_separate_from_cache_protocol(self):
        with tempfile.TemporaryDirectory() as folder, patch("torch.nn.Module.cuda", lambda net: net):
            path = Path(folder) / "last.pt"
            state = dict(protocol=PROTOCOL, world=1, seed=42, adapter=RefinementAdapter().state_dict())
            atomic_save(state, path)
            with self.assertRaisesRegex(ValueError, "Local Top-K"):
                load_adapter(path)
            with patch.object(sys, "argv", ["run.py", "train", "--resume", str(path)]):
                with self.assertRaisesRegex(ValueError, "Local Top-K"):
                    train(run.arguments(), rank=0, world=1)
            state["protocol"] = ADAPTER_PROTOCOL
            atomic_save(state, path)
            net, _ = load_adapter(path)
            self.assertFalse(net.training)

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
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, ["method", "hr_pct", "psnr", "ssim", "lpips"])
                self.assertEqual(len(list(reader)), 5)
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
