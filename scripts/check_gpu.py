"""Exercise the CUDA renderer and the three gradients needed by the adapter."""

import torch
import xformers
from depth_anything_3.api import DepthAnything3
from depth_anything_3.model.utils.gs_renderer import render_3dgs
from depth_anything_3.specs import Gaussians


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check nvidia-smi and the PyTorch CUDA wheel.")
    print("torch", torch.__version__, "CUDA", torch.version.cuda, "xformers", xformers.__version__)
    print("DA3", DepthAnything3.__name__, "GPU", torch.cuda.get_device_name(0),
          "visible", torch.cuda.device_count(), "BF16", torch.cuda.is_bf16_supported())
    device = "cuda"
    sample = Gaussians(
        means=torch.tensor([[[0., 0., 2.]]], device=device),
        rotations=torch.tensor([[[1., 0., 0., 0.]]], device=device),
        scales=torch.full((1, 1, 3), 0.12, device=device, requires_grad=True),
        opacities=torch.full((1, 1), 0.7, device=device, requires_grad=True),
        harmonics=torch.zeros((1, 1, 3, 9), device=device, requires_grad=True),
    )
    view = torch.eye(4, device=device)[None]
    k = torch.tensor([[[1., 0., .5], [0., 1., .5], [0., 0., 1.]]], device=device)
    rgb, _ = render_3dgs(view, k, (64, 64), sample)
    if rgb.shape != (1, 3, 64, 64) or not torch.isfinite(rgb).all() or rgb.max() <= 0:
        raise RuntimeError("Invalid synthetic gsplat image")
    rgb.sum().backward()
    for field in ("scales", "opacities", "harmonics"):
        grad = getattr(sample, field).grad
        if grad is None or not torch.isfinite(grad).all() or not grad.abs().sum() > 0:
            raise RuntimeError(f"Invalid gradient for {field}")
    print("CUDA render + backward OK")


if __name__ == "__main__":
    main()
