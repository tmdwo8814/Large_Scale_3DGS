#!/usr/bin/env bash
# Run in an activated Python 3.11 environment with nvcc, git and g++ on PATH.
set -euo pipefail
cd "$(dirname "$0")/.."
python -c 'import sys; assert sys.version_info[:2] == (3,11), "Use Python 3.11"'
command -v nvcc
command -v g++
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
export TORCH_CUDA_ARCH_LIST=8.9
export MAX_JOBS="${MAX_JOBS:-4}"
nvcc --version
python -m pip install -c constraints-gpu.txt setuptools wheel ninja packaging numpy pillow huggingface-hub
python -m pip install -c constraints-gpu.txt torch torchvision xformers \
  --index-url https://download.pytorch.org/whl/cu121
da3=third_party/Depth-Anything-3
commit=3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
if [[ ! -d "$da3/.git" ]]; then
    git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git "$da3"
    git -C "$da3" checkout --detach "$commit"
fi
if [[ "$(git -C "$da3" rev-parse HEAD)" != "$commit" ]]; then
    echo "Check DA3 revision. Expected $commit" >&2
    exit 1
fi
python -m pip install -c constraints-gpu.txt -e "$da3" lpips
python -m pip install -c constraints-gpu.txt --no-build-isolation \
  'git+https://github.com/nerfstudio-project/gsplat.git@0b4dddf04cb687367602c01196913cde6a743d70'
python -m pip check
python -c 'import torch, torchvision, xformers; print(torch.__version__, torch.version.cuda, torchvision.__version__, xformers.__version__)'
# Prime AlexNet while an internet connection is available.
python -c 'from scripts.metrics import lpips_network; lpips_network()'
