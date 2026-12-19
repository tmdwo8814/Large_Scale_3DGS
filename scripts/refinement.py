"""Patch selection and residual refinement on the original DA3 pixel lattice."""

import torch
from torch import nn

PATCH = 28
N_PATCHES = 6 * 9 * 16
BUDGET = N_PATCHES // 4


@torch.no_grad()
def geometry_score(depth, k, w2c, threshold=0.05):
    """Pool valid comparisons across other views and pixels of each LR patch."""
    views, height, width = depth.shape
    if height % PATCH or width % PATCH:
        raise ValueError("LR dimensions must be multiples of 28")
    y, x = torch.meshgrid(torch.arange(height, device=depth.device),
                          torch.arange(width, device=depth.device), indexing="ij")
    pixels = torch.stack([x + 0.5, y + 0.5, torch.ones_like(x)]).reshape(3, -1)
    z = depth.flatten(1)
    r, t = w2c[:, :3, :3], w2c[:, :3, 3:4]
    camera = (torch.linalg.inv(k) @ pixels) * z[:, None]
    world = r.transpose(1, 2) @ (camera - t)
    hits, count = torch.zeros_like(z), torch.zeros_like(z)
    # Offset i pairs each source with exactly one different view, avoiding a V*V*H*W buffer.
    for i in range(1, views):
        other = (torch.arange(views, device=z.device) + i) % views
        xyz = r[other] @ world + t[other]
        projected_z = xyz[:, 2]
        uv = (k[other] @ xyz)[:, :2] / projected_z[:, None].clamp_min(1e-8)
        u, v = uv.unbind(1)
        valid = ((z > 0) & torch.isfinite(z) & (projected_z > 0) & torch.isfinite(projected_z)
                 & (u >= 0) & (u < width) & (v >= 0) & (v < height))
        # Pixel centres lie at i + 0.5, so floor selects the nearest depth sample.
        pos = v.long().clamp(0, height - 1) * width + u.long().clamp(0, width - 1)
        observed = z[other].gather(1, pos)
        valid &= (observed > 0) & torch.isfinite(observed)
        count += valid
        hits += valid & ((observed - projected_z).abs() < threshold * projected_z)

    def pool(values):
        return values.reshape(views, height // PATCH, PATCH, width // PATCH, PATCH).sum((2, 4))

    return pool(hits) / pool(count).clamp_min(1)


def select(method, scene, seed=0):
    device = scene["hr"].device
    if method == "baseline":
        return None
    if method == "full":
        return torch.arange(N_PATCHES, device=device)
    if method == "random":
        rng = torch.Generator(device=device).manual_seed(seed)
        return torch.randperm(N_PATCHES, device=device, generator=rng)[:BUDGET]
    score = scene["detail"]
    if method == "ours":
        score = score * geometry_score(scene["depth"], scene["K"], scene["w2c"])
    elif method not in ("detail", "q1", "q2", "q3", "q4"):
        raise ValueError(f"Unknown strategy: {method}")
    order = torch.argsort(score.flatten(), descending=True, stable=True)
    start = (4 - int(method[1])) * BUDGET if method.startswith("q") else 0
    return order[start:start + BUDGET]


def patch_inputs(hr, indices):
    """Gather RGB from selected patches and corresponding Gaussian indices only."""
    views, height, width, _ = hr.shape
    p = PATCH * 2
    rows, cols = height // p, width // p
    view = indices // (rows * cols)
    row, col = (indices // cols) % rows, indices % cols
    rgb = hr.view(views, rows, p, cols, p, 3).permute(0, 1, 3, 5, 2, 4)[view, row, col]
    offsets = torch.arange(PATCH, device=indices.device)
    base = (view * rows + row) * PATCH * (width // 2) + col * PATCH
    pixels = base[:, None, None] + offsets[:, None] * (width // 2) + offsets
    return rgb.float() / 255, pixels.flatten()


class RefinementAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb = nn.Sequential(nn.Conv2d(3, 64, 3, stride=2, padding=1), nn.ReLU())
        self.fuse = nn.Sequential(nn.Conv2d(64 + 31, 64, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(64, 31, 1))
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(self, scene, indices):
        rgb, ids = patch_inputs(scene["hr"], indices)
        scale = scene["scales"].index_select(0, ids)
        opacity = scene["opacities"].index_select(0, ids)
        sh = scene["harmonics"].index_select(0, ids)
        attrs = torch.cat((scale, opacity[:, None], sh.flatten(1)), dim=-1)
        attrs = attrs.reshape(-1, PATCH, PATCH, 31).permute(0, 3, 1, 2)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=rgb.is_cuda):
            delta = self.fuse(torch.cat((self.rgb(rgb), attrs), dim=1))
        delta = delta.permute(0, 2, 3, 1).reshape(-1, 31).float()
        # Log-scale and logit-opacity updates. This form also preserves p=0 and p=1.
        new_scale = scale * delta[:, :3].clamp(-10, 10).exp()
        new_opacity = opacity / (opacity + (1 - opacity) * (-delta[:, 3]).clamp(-10, 10).exp())
        new_sh = sh + delta[:, 4:].reshape_as(sh)
        return {
            "scales": scene["scales"].index_copy(0, ids, new_scale),
            "opacities": scene["opacities"].index_copy(0, ids, new_opacity),
            "harmonics": scene["harmonics"].index_copy(0, ids, new_sh),
        }
