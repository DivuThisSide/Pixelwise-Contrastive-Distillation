#!/usr/bin/env bash
# Models: all taken from the original PCD paper (ICCV 2023): MoCo v3 ResNet-50 teacher (frozen) -> ResNet-18 student.
# Hardware: Google Colab (1x T4), Kaggle (2x T4), Slurm cluster (1x RTX 6000 Ada, 40 CPUs, 24 h per job).
# The job that runs inside the tmux "train" window. Normally started by tmux/start.sh, not by hand.
# Safe to re-run: finished runs (DONE) are skipped and unfinished ones resume from checkpoint_last.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
cd "$REPO"
# shellcheck disable=SC1091
source "$HERE/config.env"
[ -n "${ENV_ACTIVATE:-}" ] && eval "$ENV_ACTIVATE"
[ -n "${GPUS:-}" ] && export CUDA_VISIBLE_DEVICES="$GPUS"
ulimit -n "$(ulimit -Hn)" 2>/dev/null || true   # DataLoader workers x GPUs need many open files
export DATA EPOCHS WARMUP BS LIN_MODE LIN_EPOCHS RUNS_DIR
[ -n "${TIME_LIMIT:-}" ] && export TIME_LIMIT
# DDP rendezvous port: the default 23456 is often taken on shared servers -> pick a free one (and free+1 for the probe)
if [ -z "${PORT:-}" ]; then
  PORT=$(python - <<'EOF'
import random, socket
for _ in range(200):
    p = random.randint(20000, 60000)
    try:
        for q in (p, p + 1):
            s = socket.socket(); s.bind(("", q)); s.close()
        print(p); break
    except OSError:
        pass
EOF
)
fi
export PORT
echo "=== DDP port $PORT"

mkdir -p "$HERE/logs"
LOG="$HERE/logs/job_$(date +%Y%m%d_%H%M%S).log"
ln -sfn "$LOG" "$HERE/logs/latest.log"
exec > >(tee -a "$LOG") 2>&1
echo "=== job start $(date) on $(hostname) | presets: $PRESETS | seeds: $SEEDS | epochs: $EPOCHS"

# 1. one-time setup: deps + teacher checkpoint (+ ImageNet-100 if missing)
if [ ! -f ckpt/r-50-1000ep.pth.tar ] || ! python -c "import timm, loguru" 2>/dev/null; then
  echo "=== setup"
  if [ ! -d "$DATA" ] && [ -n "${IMAGENET_ROOT:-}" ]; then
    bash scripts/setup_gpu.sh "$IMAGENET_ROOT" "$DATA" || { echo "setup failed"; exit 1; }
  else
    bash scripts/setup_gpu.sh || { echo "setup failed"; exit 1; }
  fi
elif [ ! -d "$DATA" ] && [ -n "${IMAGENET_ROOT:-}" ]; then
  python tools/make_imagenet100.py "$IMAGENET_ROOT" "$DATA" || exit 1
fi
[ -d "$DATA/train" ] || { echo "DATA=$DATA has no train/ folder: fix tmux/config.env"; exit 1; }

# 2. CPU correctness tests of the losses (seconds)
echo "=== tests"
python tests/test_pcd_dn.py || { echo "tests failed, not training"; exit 1; }

# 3. the runs
for seed in $SEEDS; do
  for preset in $PRESETS; do
    echo "=== $(date '+%F %T') $preset seed=$seed"
    # shellcheck disable=SC2086
    for attempt in $(seq 1 20); do   # a crashed run resumes from checkpoint_last on the next attempt
      [ -f "$RUNS_DIR/${preset}_e${EPOCHS}_s${seed}/linear_probe.json" ] && break
      [ "$attempt" -gt 1 ] && echo "=== retry $attempt for $preset seed=$seed (resuming)"
      SEED=$seed bash scripts/run_pcd_dn_ablation.sh "$preset" || echo "!!! $preset seed=$seed attempt $attempt failed (exit $?)"
    done
  done
done

echo "=== summary"
python tools/summarize_runs.py "$RUNS_DIR"
echo "=== job end $(date)"
