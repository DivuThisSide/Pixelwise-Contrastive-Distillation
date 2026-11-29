#!/usr/bin/env bash
# Models: all taken from the original PCD paper (ICCV 2023): MoCo v3 ResNet-50 teacher (frozen) -> ResNet-18 student.
# Hardware: Google Colab (1x T4), Kaggle (2x T4), Slurm cluster (1x RTX 6000 Ada, 40 CPUs, 24 h per job).
#SBATCH --job-name=pcd
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=23:55:00
#SBATCH --output=slurm_logs/%x_%j.out
# One preset (scripts/presets.txt) = pre-train + backbone export + linear probe, on 1 GPU.
#   sbatch --job-name=pcd_dn_full scripts/slurm_pcd.sbatch dn_full [SEED]
# Cluster limits: 1 GPU/user, 40 CPUs and 4 GB RAM per CPU per job, 24 h per job. Training stops cleanly before
# 24 h and the job resubmits itself; the next job resumes from checkpoint_last.pth.tar.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
PRESET=${1:?preset name from scripts/presets.txt}
SEED=${2:-0}
export PATH="${PCD_ENV:-$HOME/pcd_env}/bin:$PATH"   # conda prefix env or venv
export DATA=${DATA:-$HOME/imagenet100}
export RUNS_DIR=${RUNS_DIR:-$PWD/runs}
export EPOCHS=${EPOCHS:-100} WARMUP=${WARMUP:-10}     # paper: 100 epochs, 10 warm-up epochs
export BS=${BS:-256}                                  # global batch; lr = 1.0 x BS/256 (paper rule; paper BS=1024)
export LIN_MODE=${LIN_MODE:-aug}                      # paper linear-probe protocol
export WORKERS=${SLURM_CPUS_PER_TASK:-16} SEED
export PORT=$((20000 + ${SLURM_JOB_ID:-0} % 20000))   # avoid clashes between jobs on the same node
export TIME_LIMIT=${TIME_LIMIT:-20.5}                  # hours of training per job (leaves time for the probe)
mkdir -p "$RUNS_DIR" slurm_logs
nvidia-smi --query-gpu=name,memory.total --format=csv

if grep -qE "^${PRESET}[[:space:]]*\|.*\{delta\}" scripts/presets.txt && [ -z "${DELTA:-}" ] \
   && [ ! -f "$RUNS_DIR/fn_calibration.json" ]; then
  python tools/calibrate_fn.py "$DATA" --teacher-ckpt ckpt/r-50-1000ep.pth.tar --images 8192 \
    -j "$WORKERS" --out "$RUNS_DIR/fn_calibration.json"
fi
ARGS=$(bash scripts/preset_args.sh "$PRESET")
export NAME=${PRESET}_e${EPOCHS}_s${SEED}
echo "=== $NAME: ${ARGS:-(vanilla PCD)}"
# shellcheck disable=SC2086
bash scripts/run_pcd.sh $ARGS --print-freq 100

if [ ! -f "$RUNS_DIR/$NAME/DONE" ]; then
  echo "not finished, resubmitting"
  sbatch --job-name="${SLURM_JOB_NAME:-pcd}" scripts/slurm_pcd.sbatch "$PRESET" "$SEED"
else
  bash scripts/run_analyses.sh || true
  python tools/summarize_runs.py "$RUNS_DIR"
fi
