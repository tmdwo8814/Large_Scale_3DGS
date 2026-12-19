"""One optimizer update per global batch, one scene per rank."""

import math
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from matrixcity import NUM_SAMPLES, OUTPUT
from metrics import psnr, reconstruction_loss, target_rgb
from refinement import RefinementAdapter, select
from scene import ADAPTER_PROTOCOL, atomic_save, get_scene, render


def sample_indices(step, world, seed):
    size = NUM_SAMPLES["train"]
    epoch, batch = divmod(step, size // world)
    order = torch.randperm(size, generator=torch.Generator().manual_seed(seed + epoch))
    return order[batch * world:(batch + 1) * world].tolist()


@torch.no_grad()
def validate(net, rank, world):
    net.eval()
    totals = torch.zeros(2, dtype=torch.float64, device="cuda")
    for i in range(rank, NUM_SAMPLES["val"], world):
        scene = get_scene("val", i)
        image = render(scene, net(scene, select("full", scene)))
        totals[0] += psnr(image, target_rgb(scene))
        totals[1] += 1
    if world > 1:
        dist.all_reduce(totals)
    if totals[1].item() != NUM_SAMPLES["val"] or not torch.isfinite(totals).all():
        raise ValueError("Incomplete or invalid validation results")
    net.train()
    return (totals[0] / totals[1]).item()


def train(args, rank, world):
    net = RefinementAdapter().cuda()
    model = DistributedDataParallel(net, device_ids=[torch.cuda.current_device()]) if world > 1 else net
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    folder = OUTPUT / "checkpoints"
    best, start = -math.inf, 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (state["protocol"], state["world"], state["seed"]) != (ADAPTER_PROTOCOL, world, args.seed):
            raise ValueError("Resume a Local Top-K run with the original split, GPU count and seed")
        net.load_state_dict(state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        best, start = state["best"], state["step"]
    elif (folder / "last.pt").exists() or (folder / "best.pt").exists():
        raise FileExistsError("Resume with --resume or use a different RA_OUTPUT directory")
    if args.steps <= start:
        raise ValueError("The requested total number of steps has already been reached")

    if rank == 0:
        print(f"Local Top-K: 3 of 12 patches per region, alternating Random and Full HR. "
              f"Checkpoints: {folder}", flush=True)
    begin = time.monotonic()
    for step in range(start, args.steps):
        index = sample_indices(step, world, args.seed)[rank]
        scene = get_scene("train", index)
        method = "random" if step % 2 == 0 else "full"
        indices = select(method, scene, seed=args.seed + step * world + rank)
        optimizer.zero_grad(set_to_none=True)
        image = render(scene, model(scene, indices))
        loss = reconstruction_loss(image, target_rgb(scene))
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite loss at step {step + 1}, {scene['name']}")
        loss.backward()
        optimizer.step()
        done = step + 1
        if rank == 0 and (done == 1 or done % 25 == 0):
            print(f"step={done} rank0_loss={loss.item():.6f} mask={method} "
                  f"samples={done * world} elapsed={time.monotonic() - begin:.1f}s", flush=True)
        if done % args.val_every == 0 or done == args.steps:
            score = validate(net, rank, world)
            improved = score > best
            best = max(best, score)
            if rank == 0:
                state = dict(adapter=net.state_dict(), optimizer=optimizer.state_dict(),
                             step=done, best=best, val_psnr=score, seed=args.seed,
                             world=world, protocol=ADAPTER_PROTOCOL)
                if improved:
                    atomic_save(state, folder / "best.pt")
                atomic_save(state, folder / "last.pt")
                print(f"step={done} val_full_psnr={score:.5f} best={best:.5f}", flush=True)
