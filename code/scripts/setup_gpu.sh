#!/usr/bin/env bash
# Models: all taken from the original PCD paper (ICCV 2023): MoCo v3 ResNet-50 teacher (frozen) -> ResNet-18 student.
# Hardware: Google Colab (1x T4), Kaggle (2x T4), Slurm cluster (1x RTX 6000 Ada, 40 CPUs, 24 h per job).
# One-time setup on the GPU machine.
#   bash scripts/setup_gpu.sh [IMAGENET_ROOT] [IMAGENET100_DST]
set -euo pipefail
cd "$(dirname "$0")/.."

python -c "import torch; assert torch.cuda.is_available(), 'CUDA torch required'; print('torch', torch.__version__, 'gpus', torch.cuda.device_count())"
pip install -q timm loguru

mkdir -p ckpt
if [ ! -f ckpt/r-50-1000ep.pth.tar ]; then
  # MoCo v3 ResNet-50, 1000 epochs (paper's default teacher). Old 'r-1000ep/...' URL in some docs now 403s.
  wget -q --show-progress -O ckpt/r-50-1000ep.pth.tar \
    https://dl.fbaipublicfiles.com/moco-v3/r-50-1000ep/r-50-1000ep.pth.tar
fi

python tests/smoke_test.py

if [ $# -ge 2 ]; then
  python tools/make_imagenet100.py "$1" "$2"
fi
