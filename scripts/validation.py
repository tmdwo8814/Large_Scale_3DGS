"""Read-only checks of cached validation scenes, separate from the paper tables."""

import csv
from statistics import mean, median

import numpy as np
import torch
import torch.distributed as dist

from matrixcity import HR, LR, NUM_SAMPLES, OUTPUT, SPLITS, intrinsics, read_cameras
from metrics import psnr, ssim, target_rgb
from refinement import select
from report import save_csv
from samples import target_in_prediction
from scene import get_scene, render, render_raw


def accumulated_alpha(black, white):
    # Before clamping: C_white - C_black = (1 - alpha) * (1 - 0).
    return (1 - (white - black).mean(dim=1, keepdim=True)).clamp(0, 1)


def context_cameras(scene, row):
    poses, fov = read_cameras(row["context_dir"])
    ctx = poses[[int(row[f"context_{i}"]) for i in range(6)]]
    predicted = scene["w2c"]
    w2c = predicted.cpu().numpy()
    gt = np.stack([target_in_prediction(ctx, c, w2c)[0] for c in ctx])
    aligned = torch.as_tensor(gt, device=predicted.device, dtype=predicted.dtype)
    views = torch.eye(4, device=predicted.device, dtype=predicted.dtype).repeat(6, 1, 1)
    views[:, :3] = predicted[:, :3]
    pred_k = scene["K"].clone()
    pred_k[:, 0] /= LR[0]
    pred_k[:, 1] /= LR[1]
    known_k = pred_k.new_tensor(intrinsics(HR, fov))
    known_k[0] /= HR[0]
    known_k[1] /= HR[1]
    return views, aligned, pred_k, known_k


def corner(tensor):
    """Bottom right quarter along each axis, i.e. 1/16 of the image."""
    h, w = tensor.shape[-2:]
    return tensor[..., 3*h//4:, 3*w//4:]


@torch.no_grad()
def inspect_scene(scene, row, out=None):
    # Re-render identical Gaussians. Only the view and background change.
    gt = target_rgb(scene)
    black = render_raw(scene)
    white = render_raw(scene, background=black.new_ones((1, 3)))
    alpha = accumulated_alpha(black, white)
    baseline = black.clamp(0, 1)
    views, aligned, pred_k, known_k = context_cameras(scene, row)
    scores = []
    for i in range(6):
        ref = scene["hr"][i].permute(2, 0, 1)[None].float() / 255
        # In-sample diagnostics only. Never change target pose or fit to target RGB.
        variants = ((views[i], pred_k[i]), (views[i], known_k), (aligned[i], known_k))
        images = [render({**scene, "target_w2c": pose, "target_k": k}) for pose, k in variants]
        scores.append(torch.stack([psnr(im, ref) for im in images]))
        if out is not None and i == 0:
            from torchvision.utils import save_image
            out.mkdir(exist_ok=True, parents=True)
            save_image(torch.cat([ref, *images]), out / "context.png", nrow=2)
            save_image(torch.cat([gt, baseline]), out / "target_baseline.png", nrow=2)
            save_image(alpha, out / "alpha.png")
    pred, known, aligned_known = torch.stack(scores).mean(0)
    common = torch.isin(select("ours", scene), select("detail", scene)).sum()
    stats = dict(target_psnr=psnr(baseline, gt), target_ssim=ssim(baseline, gt),
                 ctx_pred_psnr=pred, ctx_known_k_psnr=known, ctx_aligned_psnr=aligned_known,
                 fx_ratio=(pred_k[:, 0, 0] / known_k[0, 0]).mean(),
                 fy_ratio=(pred_k[:, 1, 1] / known_k[1, 1]).mean(),
                 residual=scene["residual"], alpha_mean=alpha.mean(),
                 alpha_corner=corner(alpha).mean(), rgb_bias=(baseline - gt).mean(),
                 rgb_bias_corner=corner(baseline - gt).mean(), common_patches=common)
    stats = {key: float(val) for key, val in stats.items()}
    if not np.isfinite(list(stats.values())).all():
        raise ValueError(f"Non-finite diagnostic for {scene['name']}")
    return {"name": scene["name"], **stats}


def summarize(rows, directory):
    rows = sorted(rows, key=lambda r: r["name"])
    if [r["name"] for r in rows] != [f"val_{i:04d}" for i in range(NUM_SAMPLES["val"])]:
        raise ValueError("Missing or duplicate validation samples")
    summary = []
    for field in rows[0]:
        if field == "name":
            continue
        vals = [r[field] for r in rows]
        summary.append(dict(metric=field, mean=mean(vals), median=median(vals),
                            min=min(vals), max=max(vals), val_0000=vals[0]))
    save_csv(directory / "per_sample.csv", rows)
    save_csv(directory / "summary.csv", summary)
    for s in summary:
        print("{metric:22} mean={mean:.5f} median={median:.5f} val_0000={val_0000:.5f}".format(**s))
    print(f"Validation diagnostics OK: {len(rows)} samples in {directory}", flush=True)


def diagnose(rank, world):
    directory = OUTPUT / "validation"
    with SPLITS.open(encoding="utf-8-sig", newline="") as stream:
        samples = [row for row in csv.DictReader(stream) if row["split"] == "val"]
    rows = []
    for i in range(rank, len(samples), world):
        scene = get_scene("val", i)
        if samples[i]["sample_id"] != scene["name"]:
            raise ValueError("Validation cache and CSV disagree")
        example = directory / scene["name"] if i in (0, 16, 32, 48) else None
        rows.append(inspect_scene(scene, samples[i], example))
    if world > 1:
        parts = [None] * world
        dist.all_gather_object(parts, rows)
        rows = [record for part in parts for record in part]
    if rank == 0:
        summarize(rows, directory)
