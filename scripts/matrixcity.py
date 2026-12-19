"""MatrixCity BigCity aerial raw poses and image IDs for this experiment."""

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("MATRIXCITY_ROOT", ROOT / "data" / "MatrixCity")).expanduser()
AERIAL = DATA / "big_city" / "aerial"
SPLITS = ROOT / "splits" / "MatrixCity_Resolution_Allocation_v1.csv"
MODEL = ROOT / "weights" / "DA3-GIANT-1.1"
CACHE = Path(os.environ.get("RA_CACHE", ROOT / "cache")).expanduser()
OUTPUT = Path(os.environ.get("RA_OUTPUT", ROOT / "outputs")).expanduser()
B5 = "train/big_high_block_5"
B6 = "train/big_high_block_6"
T6 = "test/big_high_block_6_test"
COUNTS = {B5: 4440, B6: 1248, T6: 171}
SOURCES = {"train": (B5, B5), "val": (B5, B5), "test": (B6, T6)}
NUM_SAMPLES = {"train": 512, "val": 64, "test": 171}
ORIGINAL = (1920, 1080)
HR = (896, 504)
LR = (448, 252)


def image_path(block, index):
    return AERIAL / block / f"{int(index):04d}.png"


@lru_cache(maxsize=3)
def read_cameras(block):
    """Return OpenCV camera-to-world poses in metres, indexed by frame_index."""
    path = AERIAL / block / "transforms.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    frames = sorted(raw["frames"], key=lambda frame: frame["frame_index"])
    if [f["frame_index"] for f in frames] != list(range(COUNTS[block])):
        raise ValueError(f"Missing or duplicate frame_index in {path}")
    c2w = np.array([f["rot_mat"] for f in frames], dtype=np.float64)
    c2w[:, :3, :3] *= 100.0  # raw aerial matrices only, leave translations in m
    c2w[:, :3, 1:3] *= -1.0  # NeRF camera axes -> OpenCV
    rot = c2w[:, :3, :3]
    if (not np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(rot), 1.0, atol=1e-5)
            or not np.isfinite(c2w).all()
            or not np.allclose(c2w[:, 3], [0, 0, 0, 1])):
        raise ValueError(f"Check raw camera convention in {path}")
    return c2w, float(raw["camera_angle_x"])


def intrinsics(size, fov_x):
    w, h = size
    f = 0.5 * w / np.tan(0.5 * fov_x)
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
