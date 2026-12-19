"""Image quality on cached scenes and wall-clock time on a single GPU."""

import hashlib
import time

import torch
import torch.distributed as dist

from matrixcity import NUM_SAMPLES, OUTPUT
from metrics import lpips_network, measure, target_rgb
from refinement import RefinementAdapter, select
from report import STRATEGIES, TABLE2, report
from samples import detail_scores, load_sample
from scene import ADAPTER_PROTOCOL, load_model, predict, render


def load_adapter(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["protocol"] != ADAPTER_PROTOCOL:
        raise ValueError("Expected a Local Top-K checkpoint trained on this split and model")
    net = RefinementAdapter()
    net.load_state_dict(data["adapter"])
    with path.open("rb") as stream:
        key = hashlib.file_digest(stream, "sha256").hexdigest()[:16]
    return net.cuda().eval(), key


def synthesize(net, scene, method, seed):
    chosen = select(method, scene, seed)
    changes = None if chosen is None else net(scene, chosen)
    return render(scene, changes), chosen


@torch.no_grad()
def evaluate(args, rank, world):
    from torchvision.utils import save_image
    from scene import get_scene

    net, key = load_adapter(args.checkpoint)
    perceptual = lpips_network().cuda()
    records = []
    for i in range(rank, NUM_SAMPLES["test"], world):
        scene = get_scene("test", i)
        gt = target_rgb(scene)
        example = OUTPUT / "qualitative" / key / scene["name"]
        if i < args.examples:
            example.mkdir(parents=True, exist_ok=True)
            save_image(gt, example / "target.png")
            save_image(scene["hr"].permute(0, 3, 1, 2).float() / 255, example / "input.png", nrow=3)
        for method, seed in STRATEGIES:
            image, chosen = synthesize(net, scene, method, seed * NUM_SAMPLES["test"] + i)
            scores = measure(image, gt, perceptual)
            records.append(dict(index=i, name=scene["name"], method=method, seed=seed, **scores))
            if i < args.examples and seed == 0:
                save_image(image, example / f"{method}.png")
                if method in ("ours", "detail"):
                    mask = torch.zeros(864, device="cuda")
                    mask[chosen] = 1
                    mask = mask.view(6, 1, 9, 16).repeat_interleave(56, 2).repeat_interleave(56, 3)
                    save_image(mask, example / f"{method}_mask.png", nrow=3)
        if rank == 0:
            print(f"Evaluated {scene['name']}", flush=True)
    if world > 1:
        parts = [None] * world
        dist.all_gather_object(parts, records)
        records = [r for part in parts for r in part]
    if rank == 0:
        report(OUTPUT / "metrics", key, rows=records, count=NUM_SAMPLES["test"])


@torch.no_grad()
def benchmark(args):
    net, key = load_adapter(args.checkpoint)
    model = load_model()
    methods = [(m, seed) for m, seed in STRATEGIES if m in TABLE2]
    times = []

    # CPU RGB arrays are decoded and resized in advance. No cached prediction is used.
    for i in range(-args.warmup, NUM_SAMPLES["test"]):
        name, hr, lr, _, ctx, pose, fov = load_sample("test", max(i, 0), verbose=False)
        offset = i % len(methods)
        for method, seed in methods[offset:] + methods[:offset]:
            torch.cuda.synchronize()
            start = time.perf_counter()
            scene = predict(model, lr, ctx, pose, fov)
            if method != "baseline":
                scene["hr"] = torch.from_numpy(hr).cuda()
            if method in ("detail", "ours"):
                scene["detail"] = torch.from_numpy(detail_scores(hr, lr)).cuda()
            if method == "baseline":
                image = render(scene)
            else:
                image, _ = synthesize(net, scene, method, seed * NUM_SAMPLES["test"] + max(i, 0))
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            if not torch.isfinite(image).all():
                raise ValueError(f"Invalid render in {name}")
            if i >= 0:
                times.append(dict(index=i, method=method, seed=seed, ms=elapsed,
                                  gpu=torch.cuda.get_device_name(), warmup=args.warmup))
            del image, scene
        print(f"Benchmark target {i}", flush=True)
    report(OUTPUT / "metrics", key, latencies=times)
