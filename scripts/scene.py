"""Shared DA3-GS inference, target renderer and versioned cache."""

import hashlib
import os

import numpy as np
import torch

from matrixcity import CACHE, HR, LR, MODEL, SPLITS, intrinsics
from prepare import DATA_REV, MODEL_REV
from samples import detail_scores, load_sample, target_in_prediction

GAUSSIAN_FIELDS = ("means", "rotations", "scales", "opacities", "harmonics")
DA3_REV = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
PROTOCOL = f"v1:{DATA_REV}:{MODEL_REV}:{DA3_REV}:" + hashlib.sha256(
    SPLITS.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
# The DA3 cache stores unranked scores and remains valid across allocation changes.
ADAPTER_PROTOCOL = f"{PROTOCOL}:local-3x4-k3:random-full"


def load_model():
    from depth_anything_3.api import DepthAnything3

    if not (MODEL / "model.safetensors").is_file():
        raise FileNotFoundError("Run python scripts/prepare.py model")
    return DepthAnything3.from_pretrained(str(MODEL)).eval().requires_grad_(False).cuda()


@torch.no_grad()
def predict(model, lr, ctx, target, target_fov):
    # The target pose is used only after the model has seen the six LR inputs.
    out = model.inference(image=list(lr), infer_gs=True, process_res=LR[0],
                          process_res_method="upper_bound_resize")
    if out.gaussians is None or out.depth.shape != (6, 252, 448):
        raise ValueError("Check DA3-GIANT-1.1 GS branch and 448 x 252 inputs")
    target_view, error = target_in_prediction(ctx, target, out.extrinsics)
    k = intrinsics(HR, target_fov)
    k[:2] /= np.array(HR)[:, None]
    geometry = dict(depth=out.depth, K=out.intrinsics, w2c=out.extrinsics,
                    target_w2c=target_view, target_k=k)
    scene = {key: torch.as_tensor(value, dtype=torch.float32, device="cuda")
             for key, value in geometry.items()}
    scene["residual"] = float(error)
    gs = out.gaussians
    n = 6 * LR[0] * LR[1]
    shapes = [(n, 3), (n, 4), (n, 3), (n,), (n, 3, 9)]
    for key, shape in zip(GAUSSIAN_FIELDS, shapes):
        tensor = getattr(gs, key)[0].float()
        if key == "opacities":
            tensor = tensor.reshape(-1)
        if tensor.shape != shape:
            raise ValueError(f"Unexpected Gaussian {key}: {tuple(tensor.shape)}")
        scene[key] = tensor.contiguous()
    return scene


def render_raw(scene, changes=None, background=None):
    """Leave RGB unclipped so a background test can measure transmittance."""
    from depth_anything_3.model.utils.gs_renderer import render_3dgs
    from depth_anything_3.specs import Gaussians

    values = scene if changes is None else {**scene, **changes}
    gs = Gaussians(**{key: values[key].unsqueeze(0) for key in GAUSSIAN_FIELDS})
    rgb, _ = render_3dgs(scene["target_w2c"][None], scene["target_k"][None], HR[::-1], gs,
                         background_color=background)
    return rgb


def render(scene, changes=None):
    return render_raw(scene, changes).clamp(0, 1)


def atomic_save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.part")
    torch.save(obj, tmp)
    tmp.replace(path)


def cache_path(split, index):
    return CACHE / split / f"{split}_{index:04d}.pt"


def get_scene(split, index, device="cuda"):
    path = cache_path(split, index)
    data = torch.load(path, weights_only=True, map_location=device)
    if data["protocol"] != PROTOCOL or data["name"] != path.stem:
        raise ValueError(f"Different split or model in {path}. Rebuild the cache.")
    return data


@torch.no_grad()
def cache_one(model, split, index, verify=False):
    name, hr, lr, target, ctx, pose, fov = load_sample(split, index, verbose=False)
    scene = predict(model, lr, ctx, pose, fov)
    if not all(torch.isfinite(v).all() for v in scene.values() if torch.is_tensor(v)):
        raise ValueError(f"Non-finite prediction for {name}")
    scene.update(name=name, protocol=PROTOCOL, hr=torch.from_numpy(hr),
                 gt=torch.from_numpy(target.copy()), detail=torch.from_numpy(detail_scores(hr, lr)))
    path = cache_path(split, index)
    atomic_save({k: v.cpu() if torch.is_tensor(v) else v for k, v in scene.items()}, path)
    if verify:
        again = get_scene(split, index)
        for key in GAUSSIAN_FIELDS:
            torch.testing.assert_close(scene[key], again[key], rtol=0, atol=0)
        original = render(scene)
        if original.max() <= 0:
            raise ValueError(f"Black target render in {name}")
        torch.testing.assert_close(original, render(again), rtol=1e-4, atol=1e-5)
        print(f"Cache round trip OK: {name}, {path.stat().st_size / 1e6:.1f} MB", flush=True)
    return path
