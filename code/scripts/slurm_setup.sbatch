#!/usr/bin/env bash
# Models: all taken from the original PCD paper (ICCV 2023): MoCo v3 ResNet-50 teacher (frozen) -> ResNet-18 student.
# Hardware: Google Colab (1x T4), Kaggle (2x T4), Slurm cluster (1x RTX 6000 Ada, 40 CPUs, 24 h per job).
#SBATCH --job-name=pcd_setup
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/%x_%j.out
# One-time setup on the cluster, as a CPU job (the login node is for light work only):
# python env, MoCo v3 teacher, ImageNet-100 at ORIGINAL resolution (closest to the paper's data pipeline).
#   cd ~/pcd && mkdir -p slurm_logs && sbatch scripts/slurm_setup.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
ENV=${PCD_ENV:-$HOME/pcd_env}
DATA=${DATA:-$HOME/imagenet100}

if [ ! -x "$ENV/bin/python" ]; then
  # Python 3.11: the system/conda-base python may be too new for the CUDA wheels (e.g. 3.14).
  CONDA=${CONDA_EXE:-$HOME/miniconda3/bin/conda}
  if [ -x "$CONDA" ]; then
    "$CONDA" create -y -q -p "$ENV" python=3.11 pip
  else
    python3.11 -m venv "$ENV"
  fi
fi
if ! "$ENV/bin/python" -c "import torch, torchvision, timm, loguru, huggingface_hub, pyarrow" 2>/dev/null; then
  "$ENV/bin/python" -m pip install -q --upgrade pip
  "$ENV/bin/python" -m pip install -q torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
  "$ENV/bin/python" -m pip install -q timm loguru huggingface_hub pyarrow pillow
fi
export PATH="$ENV/bin:$PATH"
python -c "import torch, torchvision; print('torch', torch.__version__, 'cuda build', torch.version.cuda)"

mkdir -p ckpt
if [ ! -f ckpt/r-50-1000ep.pth.tar ]; then
  wget -q -O ckpt/r-50-1000ep.pth.tar https://dl.fbaipublicfiles.com/moco-v3/r-50-1000ep/r-50-1000ep.pth.tar
fi
ls -la ckpt

python tests/smoke_test.py
python tests/test_pcd_dn.py
python tests/test_xattn.py

n_train=$(find "$DATA/train" -name '*.jpg' 2>/dev/null | wc -l || true)
if [ "$n_train" -lt 126689 ]; then
  python tools/prepare_hf_imagenet100.py "$DATA" --short-side 0 --cache-dir "$HOME/.cache/hf_imagenet100" \
    --workers "${SLURM_CPUS_PER_TASK:-16}"
  rm -rf "$HOME/.cache/hf_imagenet100"   # the parquet download (~15 GB) is no longer needed
fi
echo "train images: $(find "$DATA/train" -name '*.jpg' | wc -l) | val images: $(find "$DATA/val" -name '*.jpg' | wc -l)"
quota 2>/dev/null || true
