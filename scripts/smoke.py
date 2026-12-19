"""Check one actual 6+1 sample on CPU and optionally run frozen DA3-GS and render."""

import argparse

import numpy as np
from PIL import Image

from matrixcity import OUTPUT, SOURCES
from samples import detail_scores, load_sample


def run_gpu(output, hr, lr, scores, ctx, target, target_fov):
    import torch
    from refinement import RefinementAdapter, geometry_score
    from scene import load_model, predict, render

    model = load_model()
    with torch.no_grad():
        scene = predict(model, lr, ctx, target, target_fov)
        print(f"DA3 depth={tuple(scene['depth'].shape)} gaussians={len(scene['means'])}")
        print(f"Context centre relative residual={scene['residual']:.4f}")
        image = render(scene)
        if image.shape != (1, 3, 504, 896) or not torch.isfinite(image).all() or image.max() <= 0:
            raise ValueError("Invalid rendered RGB")
        scene["hr"] = torch.from_numpy(hr).cuda()
        consistency = geometry_score(scene["depth"], scene["K"], scene["w2c"])
        combined = torch.from_numpy(scores).cuda() * consistency
        chosen = torch.argsort(combined.flatten(), descending=True, stable=True)[:216]
        if not torch.isfinite(combined).all() or combined.max() <= 0:
            raise ValueError("No valid multi-view patch scores. Check predicted poses and depths.")
        net = RefinementAdapter().cuda().eval()
        corrected = render(scene, net(scene, chosen))
        torch.testing.assert_close(corrected, image, rtol=1e-4, atol=1e-5)
        np.savez(output / "allocation.npz", C=consistency.cpu().numpy(),
                 S=combined.cpu().numpy(), top216=chosen.cpu().numpy())
        print("Zero residual render OK, selected 216/864")
        rgb = image[0].permute(1, 2, 0).mul(255).round().byte().cpu().numpy()
        Image.fromarray(rgb).save(output / "baseline.png")
        np.savez(output / "geometry.npz", depth=scene["depth"].cpu().numpy(),
                 K_lr=scene["K"].cpu().numpy(), w2c=scene["w2c"].cpu().numpy(),
                 target_w2c=scene["target_w2c"].cpu().numpy(), relative_residual=scene["residual"])
        print(f"GPU OK, peak allocated={torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=list(SOURCES), default="val")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--gpu", action="store_true", help="also infer Gaussians and render")
    args = parser.parse_args()
    name, hr, lr, gt, ctx, target, target_fov = load_sample(args.split, args.index)
    scores = detail_scores(hr, lr)
    top = np.argsort(-scores.ravel(), kind="stable")[:216]
    if (hr.shape != (6, 504, 896, 3) or lr.shape != (6, 252, 448, 3)
            or gt.shape != (504, 896, 3) or scores.shape != (6, 9, 16)
            or not np.isfinite(scores).all() or len(np.unique(top)) != 216):
        raise ValueError("Unexpected sample or patch layout")
    output = OUTPUT / name
    output.mkdir(exist_ok=True, parents=True)
    np.savez(output / "detail.npz", E=scores, top216=top)
    Image.fromarray(gt).save(output / "target.png")
    print(f"HR={hr.shape} LR={lr.shape} target={gt.shape}")
    print(f"CPU OK, detail-only patches={len(top)}/{scores.size}, outputs/{name}/")
    if args.gpu:
        run_gpu(output, hr, lr, scores, ctx, target, target_fov)


if __name__ == "__main__":
    main()
