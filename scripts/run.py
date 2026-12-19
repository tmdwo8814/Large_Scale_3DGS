"""Single-node torchrun entry point for the MatrixCity experiment."""

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist

from matrixcity import CACHE, NUM_SAMPLES, OUTPUT

BEST_CHECKPOINT = OUTPUT / "checkpoints/best.pt"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    jobs = parser.add_subparsers(required=True, dest="job")
    cache = jobs.add_parser("cache")
    cache.add_argument("--split", choices=["all", *NUM_SAMPLES], default="all")
    cache.add_argument("--rebuild", action="store_true")
    cache.add_argument("--diagnose", action="store_true",
                       help="inspect frozen renders after caching --split val")
    train = jobs.add_parser("train")
    train_eval = jobs.add_parser("train_eval", help="train and evaluate the best validation checkpoint")
    train_eval.set_defaults(checkpoint=BEST_CHECKPOINT, examples=0)
    for command in (train, train_eval):
        command.add_argument("--steps", type=int, default=3000)
        command.add_argument("--val-every", type=int, default=250)
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--resume", type=Path)
    evaluate = jobs.add_parser("evaluate")
    evaluate.add_argument("--examples", type=int, default=3)
    benchmark = jobs.add_parser("benchmark")
    benchmark.add_argument("--warmup", type=int, default=5)
    for command in (evaluate, benchmark):
        command.add_argument("--checkpoint", type=Path, default=BEST_CHECKPOINT)
    args = parser.parse_args()
    if args.job == "cache" and args.diagnose and args.split != "val":
        parser.error("--diagnose requires --split val")
    return args


def cache_scenes(args, rank, world):
    from scene import cache_one, cache_path, get_scene, load_model

    model = load_model()
    splits = list(NUM_SAMPLES) if args.split == "all" else [args.split]
    print(f"Cache directory: {CACHE}", flush=True)
    for split in splits:
        for i in range(rank, NUM_SAMPLES[split], world):
            path = cache_path(split, i)
            if path.exists() and not args.rebuild:
                get_scene(split, i, device="cpu")
                continue
            cache_one(model, split, i, verify=i == rank)
            print(f"rank {rank}: {path.name}", flush=True)


def check_cache():
    """Check the expected filenames without reading all the cached tensors again."""
    from scene import cache_path

    for split, count in NUM_SAMPLES.items():
        paths = (cache_path(split, i) for i in range(count))
        missing = [p for p in paths if not p.is_file() or p.stat().st_size == 0]
        if missing:
            raise FileNotFoundError(f"{len(missing)} missing or empty {split} files, first: {missing[0]}")
        print(f"Cache files OK {split}={count}", flush=True)


def run_training(args, rank, world):
    from train import train

    if args.job == "train_eval" and rank == 0:
        check_cache()
    torch.manual_seed(args.seed)
    train(args, rank, world)
    if args.job == "train_eval":
        from evaluate import evaluate

        # Rank zero writes best.pt after the validation all-reduce.
        if world > 1:
            dist.barrier()
        if rank == 0:
            print(f"Training complete. Evaluating {args.checkpoint}", flush=True)
        evaluate(args, rank, world)


def main():
    args = arguments()
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if args.job == "benchmark" and world != 1:
        raise ValueError("Latency measurement needs exactly one GPU")
    torch.cuda.set_device(local_rank)
    print(f"job={args.job} rank={rank}/{world} GPU={torch.cuda.get_device_name()} "
          f"peak memory will be reported at completion", flush=True)
    if args.job == "cache":
        cache_scenes(args, rank, world)
    if args.job != "cache" or args.diagnose:
        if world > 1:
            dist.init_process_group("nccl")
        try:
            if args.job == "cache":
                from validation import diagnose
                diagnose(rank, world)
            elif args.job in ("train", "train_eval"):
                run_training(args, rank, world)
            elif args.job == "evaluate":
                from evaluate import evaluate
                evaluate(args, rank, world)
            else:
                from evaluate import benchmark
                benchmark(args)
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
    print(f"rank={rank} done, peak allocated={torch.cuda.max_memory_allocated()/2**30:.2f} GiB")


if __name__ == "__main__":
    main()
