#!/usr/bin/env bash
# Models: all taken from the original PCD paper (ICCV 2023): MoCo v3 ResNet-50 teacher (frozen) -> ResNet-18 student.
# Hardware: Google Colab (1x T4), Kaggle (2x T4), Slurm cluster (1x RTX 6000 Ada, 40 CPUs, 24 h per job).
#SBATCH --job-name=pcd_all
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=23:55:00
#SBATCH --output=slurm_logs/%x_%j.out
# ONE job that does everything, for clusters that allow only one running job per user:
# setup (env, teacher, ImageNet-100; skipped once done) -> presets one after another (pre-train + export + linear
# probe). Before the 24 h limit it saves, resubmits itself, and the next job continues where this one stopped.
#   cd ~/pcd && mkdir -p slurm_logs && sbatch scripts/slurm_all.sbatch [preset ...]
# Default order (SEED=0; set SEED=1 for repeats): the three cross-attention CKA variants first (pcd also serves as the
# PCD-DN baseline), then PCD-DN and its leave-one-out ablations, then extra cross-attention variants.
# After every finished run, scripts/run_analyses.sh updates the CKA table and the fresh-block controls.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
JOB_START=$(date +%s)
JOB_HOURS=${JOB_HOURS:-23.9}       # must match --time
PROBE_RESERVE=${PROBE_RESERVE:-3}  # hours kept free after training for export + paper linear probe
PRESETS=("$@")
[ ${#PRESETS[@]} -gt 0 ] || PRESETS=(pcd pcd_nomhsa pcd_xattn dn_full pcd_xattn_leak dn_intra_fn dn_pixq_fn                                      dn_pixq_intra pcd_xattn_drop dn_full_fnq)
SEED=${SEED:-0}

hours_left() { python3 -c "import time; print(f'{$JOB_HOURS - (time.time() - $JOB_START) / 3600:.2f}')"; }
resubmit() {
  echo ">>> resubmitting to continue: ${PRESETS[*]}"
  sbatch --dependency=afterany:"${SLURM_JOB_ID:-0}" --export=ALL,SEED="$SEED" scripts/slurm_all.sbatch "${PRESETS[@]}"
  exit 0
}

# ---- setup (idempotent: env / teacher / data are skipped if already present) ----
bash scripts/slurm_setup.sbatch
export PATH="${PCD_ENV:-$HOME/pcd_env}/bin:$PATH"
export DATA=${DATA:-$HOME/imagenet100}
export RUNS_DIR=${RUNS_DIR:-$PWD/runs}
export EPOCHS=${EPOCHS:-100} WARMUP=${WARMUP:-10}   # paper schedule
export BS=${BS:-256}                                # global batch; lr = 1.0 x BS/256
export LIN_MODE=${LIN_MODE:-aug}                    # paper linear-probe protocol
export WORKERS=${SLURM_CPUS_PER_TASK:-16} SEED
export SAVE_FREQ=$EPOCHS                             # keep only the final checkpoint (disk quota)
export PORT=$((20000 + ${SLURM_JOB_ID:-0} % 20000))
mkdir -p "$RUNS_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv

if [ ! -f "$RUNS_DIR/fn_calibration.json" ] && grep -qE "\{delta\}" scripts/presets.txt; then
  python tools/calibrate_fn.py "$DATA" --teacher-ckpt ckpt/r-50-1000ep.pth.tar --images 8192 \
    -j "$WORKERS" --out "$RUNS_DIR/fn_calibration.json"
fi

# ---- runs ----
for PRESET in "${PRESETS[@]}"; do
  export NAME=${PRESET}_e${EPOCHS}_s${SEED}
  if [ -f "$RUNS_DIR/$NAME/linear_probe.json" ]; then echo "=== $NAME already finished"; continue; fi
  left=$(hours_left)
  train_budget=$(python3 -c "print(f'{$left - $PROBE_RESERVE:.2f}')")
  if python3 -c "import sys; sys.exit(0 if $train_budget < 1.0 else 1)"; then resubmit; fi
  ARGS=$(bash scripts/preset_args.sh "$PRESET")
  echo "=== $NAME: ${ARGS:-(vanilla PCD)} | ${left} h left in this job, training budget ${train_budget} h"
  # shellcheck disable=SC2086
  TIME_LIMIT=$train_budget bash scripts/run_pcd.sh $ARGS --print-freq 100
  [ -f "$RUNS_DIR/$NAME/linear_probe.json" ] || resubmit   # stopped on the time budget -> continue next job
  bash scripts/run_analyses.sh || echo "!!! analyses failed (training continues)"
done
python tools/summarize_runs.py "$RUNS_DIR"
echo ">>> all presets finished"
