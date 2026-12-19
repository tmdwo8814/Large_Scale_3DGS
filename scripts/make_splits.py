"""Generate and audit the replacement split using only MatrixCity poses."""

import argparse
import csv
from pathlib import Path

import numpy as np

from matrixcity import B5, B6, T6, NUM_SAMPLES, SOURCES, SPLITS, read_cameras

SEED = 42
FIELDS = ["split", "sample_id", "context_dir", "target_dir",
          *(f"context_{i}" for i in range(6)), "target", "min_overlap"]


def ground(c2w, fov, grid=False):
    """Intersect corners or 16 x 9 cell centres of each image with the z=0 plane."""
    def axis(n):
        return (np.arange(n) + 0.5) * 2 / n - 1 if grid else [-1, 1]

    x, y = np.meshgrid(axis(16), axis(9))
    slope = np.tan(fov / 2)
    rays = np.stack([x * slope, y * slope * 9 / 16, np.ones_like(x)], -1).reshape(-1, 3)
    dirs = rays @ c2w[:, :3, :3].transpose(0, 2, 1)
    if (dirs[:, :, 2] >= 0).any():
        raise ValueError("Expected aerial cameras looking down at z=0")
    center = c2w[:, None, :3, 3]
    return center - dirs * (center[:, :, 2:] / dirs[:, :, 2:])


def pools(cameras):
    poses, fov = cameras[B5]
    bounds = np.concatenate([ground(poses, fov), poses[:, None, :3, 3]], axis=1)
    interior = bounds[:, :, 0].min(1) > -600
    return {
        "train": np.flatnonzero(interior & (bounds[:, :, 1].max(1) < -190)),
        "val": np.flatnonzero(interior & (bounds[:, :, 1].min(1) > -110)),
        "test": np.arange(len(cameras[B6][0])),
    }


def generate(cameras):
    rng = np.random.default_rng(SEED)
    for split, ids in pools(cameras).items():
        ctx_dir, tgt_dir = SOURCES[split]
        cp, cf = cameras[ctx_dir]
        tp, tf = cameras[tgt_dir]
        targets = (np.arange(len(tp)) if split == "test" else
                   np.sort(rng.choice(ids, NUM_SAMPLES[split], replace=False)))
        points = ground(tp[targets], tf, grid=True)
        centers = cp[ids, :3, 3]
        rotations = cp[ids, :3, :3]
        limit = np.tan(cf / 2) * np.array([1, 9 / 16])
        for i, target in enumerate(targets):
            # Row-vector form of the world-to-camera projection.
            xyz = (points[i] - centers[:, None, :]) @ rotations
            inside = ((xyz[:, :, 2] > 0)
                      & (np.abs(xyz[:, :, 0]) <= limit[0] * xyz[:, :, 2])
                      & (np.abs(xyz[:, :, 1]) <= limit[1] * xyz[:, :, 2]))
            scores = inside.sum(axis=1)
            used = {tuple(tp[target, :3, 3].round(3))}
            chosen = []
            for j in np.argsort(-scores, kind="stable"):
                loc = tuple(centers[j].round(3))
                if loc in used:
                    continue
                used.add(loc)
                chosen.append(ids[j])
                if len(chosen) == 6:
                    break
            if len(chosen) != 6 or scores[j] == 0:
                raise ValueError(f"No six overlapping contexts for {split} {target}")
            yield [split, f"{split}_{i:04d}", ctx_dir, tgt_dir, *chosen,
                   target, f"{scores[j] / points.shape[1]:.6f}"]


def audit(path, cameras):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != sum(NUM_SAMPLES.values()):
        raise ValueError("Unexpected sample count")
    for split, ids in pools(cameras).items():
        subset = [r for r in rows if r["split"] == split]
        ctx_dir, tgt_dir = SOURCES[split]
        cp, tp = cameras[ctx_dir][0], cameras[tgt_dir][0]
        targets = {int(r["target"]) for r in subset}
        valid = set(ids)
        if len(subset) != NUM_SAMPLES[split] or len(targets) != len(subset):
            raise ValueError(f"Incorrect or repeated targets for {split}")
        if split == "test" and targets != set(range(len(tp))):
            raise ValueError("Missing official test targets")
        if split != "test" and not targets <= valid:
            raise ValueError(f"Target outside {split} region")
        for i, row in enumerate(subset):
            indices = [int(row[f"context_{k}"]) for k in range(6)]
            if (row["sample_id"] != f"{split}_{i:04d}" or not set(indices) <= valid
                    or (row["context_dir"], row["target_dir"]) != (ctx_dir, tgt_dir)):
                raise ValueError(f"Incorrect paths or indices: {row}")
            centers = np.vstack([cp[indices, :3, 3], tp[int(row["target"]), :3, 3]])
            if len(np.unique(centers.round(3), axis=0)) != 7:
                raise ValueError(f"Repeated camera position: {row}")
        worst = min(float(r["min_overlap"]) for r in subset)
        print(f"{split:5}  samples={len(subset)}  context pool={len(ids)}  min_overlap={worst:.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="audit an existing file without writing")
    parser.add_argument("--output", type=Path, default=SPLITS)
    args = parser.parse_args()
    cameras = {block: read_cameras(block) for block in (B5, B6, T6)}
    if not args.check:
        rows = list(generate(cameras))
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(FIELDS)
            writer.writerows(rows)
    audit(args.output, cameras)
    print("OK", args.output.name)


if __name__ == "__main__":
    main()
