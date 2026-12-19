#!/usr/bin/env bash
#SBATCH --job-name=RA3DGS
#SBATCH --partition=batch_grad
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:high_perf:4
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=6-00:00:00
#SBATCH --output=logs/slurm-%j.out
#SBATCH --export=ALL
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script with sbatch from the project root}"
: "${MATRIXCITY_ROOT:?Export MATRIXCITY_ROOT before submitting}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export PYTHONUNBUFFERED=1
export TORCH_CUDA_ARCH_LIST=8.9
echo "host=$(hostname), conda=${CONDA_DEFAULT_ENV:-unknown}, data=$MATRIXCITY_ROOT"
git rev-parse HEAD
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# A single Slurm task owns all requested GPUs. torchrun spawns one worker per visible device.
srun --ntasks=1 bash -euo pipefail -c '
    python - <<PY
import os, torch
devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print("Visible devices", devices)
expected = int(os.environ.get("SLURM_GPUS_ON_NODE", len(devices)))
if len(devices) != expected or not devices or any("RTX 6000 Ada" not in name for name in devices):
    raise RuntimeError("Check the allocated GPU count and RTX 6000 Ada node")
PY
    exec torchrun --standalone --nproc-per-node=gpu scripts/run.py "$@"
' bash "$@"
