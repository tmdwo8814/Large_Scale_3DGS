"""Dataset samples, camera alignment and HR/LR residuals."""

import csv

import numpy as np
from PIL import Image

from matrixcity import (HR, LR, NUM_SAMPLES, ORIGINAL, SOURCES, SPLITS,
                        image_path, read_cameras)


def load_rgb(block, index):
    path = image_path(block, index)
    if not path.exists():
        raise FileNotFoundError(f"{path.name} missing in {block}. Run prepare.py preview or rgb.")
    with Image.open(path) as im:
        if im.size != ORIGINAL:
            raise ValueError(f"Expected {ORIGINAL}, received {im.size} for {path}")
        return im.convert("RGB").resize(HR, Image.Resampling.LANCZOS)


def load_sample(split, index, verbose=True):
    if not 0 <= index < NUM_SAMPLES[split]:
        raise IndexError(f"Invalid index for {split}: {index}")
    with SPLITS.open(encoding="utf-8-sig", newline="") as f:
        row = [row for row in csv.DictReader(f) if row["split"] == split][index]
    src, dst = SOURCES[split]
    if (row["context_dir"], row["target_dir"]) != (src, dst):
        raise ValueError("Incorrect block names in split CSV")
    ids = [int(row[f"context_{i}"]) for i in range(6)]
    target = int(row["target"])
    poses, fov = read_cameras(src)
    alt, target_fov = read_cameras(dst) if src != dst else (poses, fov)
    hr = [load_rgb(src, i) for i in ids]
    lr = [im.resize(LR, Image.Resampling.LANCZOS) for im in hr]
    gt = np.asarray(load_rgb(dst, target))
    if verbose:
        print(f"{row['sample_id']}: context={ids}, target={target}")
    return row["sample_id"], np.stack(hr), np.stack(lr), gt, poses[ids], alt[target], target_fov


def detail_scores(hr, lr):
    up = np.stack([Image.fromarray(im).resize(HR, Image.Resampling.BICUBIC) for im in lr])
    diff = np.abs(hr.astype(np.float32) - up) / 255.0
    return diff.reshape(6, 9, 56, 16, 56, 3).mean(axis=(2, 4, 5))


def target_in_prediction(ctx, target, predicted_w2c):
    """Fit GT -> DA3 similarity on context rotations and centres, then move target."""
    if predicted_w2c.shape not in ((6, 3, 4), (6, 4, 4)):
        raise ValueError(f"Unexpected extrinsics shape {predicted_w2c.shape}")
    homogeneous = np.tile(np.eye(4), (6, 1, 1))
    homogeneous[:, :3] = predicted_w2c[:, :3]
    pred = np.linalg.inv(homogeneous)
    relative = pred[:, :3, :3] @ ctx[:, :3, :3].transpose(0, 2, 1)
    u, _, vh = np.linalg.svd(relative.mean(0))
    rotation = u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vh))]) @ vh
    x = ctx[:, :3, 3] @ rotation.T
    y = pred[:, :3, 3]
    dx, dy = x - x.mean(0), y - y.mean(0)
    scale = (dx * dy).sum() / (dx * dx).sum()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid context alignment scale. Check order and camera convention.")
    translation = y.mean(0) - scale * x.mean(0)
    residual = np.linalg.norm(scale * dx - dy) / np.linalg.norm(dy)
    out = np.eye(4)
    out[:3, :3] = rotation @ target[:3, :3]
    out[:3, 3] = scale * rotation @ target[:3, 3] + translation
    return np.linalg.inv(out), residual
