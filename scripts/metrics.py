"""RGB metrics for an entire target frame in [0,1], tensor layout 1 x 3 x H x W."""

import torch
import torch.nn.functional as F


def target_rgb(scene):
    return scene["gt"].permute(2, 0, 1)[None].float() / 255


def psnr(image, target):
    return -10 * torch.log10(F.mse_loss(image, target).clamp_min(1e-12))


def ssim(image, target):
    # Same 11x11 Gaussian, sigma=1.5, and valid pixels for loss and evaluation.
    coords = torch.arange(-5, 6, device=image.device, dtype=image.dtype)
    weights = torch.softmax(-coords.square() / (2 * 1.5**2), dim=0)
    kernel = torch.outer(weights, weights)[None, None].expand(3, 1, 11, 11)
    moments = torch.cat([image, target, image.square(), target.square(), image * target])
    x, y, x2, y2, xy = F.conv2d(moments, kernel, groups=3).chunk(5)
    numerator = (2*x*y + 0.01**2) * (2*(xy - x*y) + 0.03**2)
    denominator = (x*x + y*y + 0.01**2) * (x2 - x*x + y2 - y*y + 0.03**2)
    return (numerator / denominator).mean()


def reconstruction_loss(image, target):
    return 0.8 * F.l1_loss(image, target) + 0.2 * (1 - ssim(image, target))


def lpips_network():
    import lpips
    return lpips.LPIPS(net="alex", version="0.1", verbose=False).eval().requires_grad_(False)


def measure(image, target, perceptual):
    scores = torch.stack((psnr(image, target), ssim(image, target),
                          perceptual(image, target, normalize=True).mean()))
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite image metric")
    return dict(zip(("psnr", "ssim", "lpips"), scores.tolist()))
