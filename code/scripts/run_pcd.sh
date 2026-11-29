#!/usr/bin/env bash
# Models: all taken from the original PCD paper (ICCV 2023): MoCo v3 ResNet-50 teacher (frozen) -> ResNet-18 student.
# Hardware: Google Colab (1x T4), Kaggle (2x T4), Slurm cluster (1x RTX 6000 Ada, 40 CPUs, 24 h per job).
# PCD pre-training + backbone export + linear probe, on all visible GPUs of one node.
#   DATA=/data/imagenet100 NAME=pcd_baseline bash scripts/run_pcd.sh [extra main_pcd.py args]
# e.g. ablation without MHSA:   NAME=pcd_nomhsa  bash scripts/run_pcd.sh --no-mhsa
#      released-code pairing:   NAME=pcd_cross   bash scripts/run_pcd.sh --pair-mode cross
# Resumes automatically from $RUNS_DIR/$NAME/checkpoint_last.pth.tar. With TIME_LIMIT (hours) set, training stops
# cleanly before the budget runs out; re-run the same command in the next session to continue.
set -euo pipefail
cd "$(dirname "$0")/.."

: "${DATA:?set DATA to an ImageFolder root with train/ and val/}"
NAME=${NAME:-pcd_baseline}
RUNS_DIR=${RUNS_DIR:-runs}
EPOCHS=${EPOCHS:-100}
BS=${BS:-256}             # global batch (paper: 1024 on 8 GPUs)
LR=${LR:-1.0}             # base lr, scaled by BS/256 (paper)
WARMUP=${WARMUP:-10}
QUEUE=${QUEUE:-65536}
WORKERS=${WORKERS:-$(nproc)}
LIN_EPOCHS=${LIN_EPOCHS:-100}
LIN_MODE=${LIN_MODE:-aug}      # aug (paper protocol) | cached (fast proxy, single GPU) | both
SAVE_FREQ=${SAVE_FREQ:-10}
AMP=${AMP:-1}                  # 1 = bf16 (Ampere+) / fp16 autocast; 0 = full fp32 like the paper
SEED=${SEED:-}                 # optional; different seeds = independent repeats of the same config
EXTRA=()
[ "$AMP" = "1" ] && EXTRA+=(--amp)
[ -n "$SEED" ] && EXTRA+=(--seed "$SEED")   # NB: a seed turns on cudnn.deterministic (slower); leave SEED unset for speed
[ -n "${SUBSET:-}" ] && EXTRA+=(--subset-frac "$SUBSET")   # e.g. SUBSET=0.3 trains on 30% of the images
OUT=$RUNS_DIR/$NAME
mkdir -p "$OUT"

RESUME=()
if [ -f "$OUT/checkpoint_last.pth.tar" ] && [ ! -f "$OUT/DONE" ]; then
  RESUME=(--resume "$OUT/checkpoint_last.pth.tar")
  echo "resuming from $OUT/checkpoint_last.pth.tar"
fi
TL=()
[ -n "${TIME_LIMIT:-}" ] && TL=(--time-limit-hours "$TIME_LIMIT")

if [ ! -f "$OUT/DONE" ]; then
  echo "$* | EPOCHS=$EPOCHS WARMUP=$WARMUP BS=$BS LR=$LR QUEUE=$QUEUE AMP=$AMP SEED=$SEED" > "$OUT/args.txt"
  python main_pcd.py "$DATA" --rank 0 --world-size 1 -md --dist-url "tcp://localhost:${PORT:-23456}" \
    --student-arch resnet18 --teacher-arch mocov3_r50 --teacher-ckpt "${TEACHER:-ckpt/r-50-1000ep.pth.tar}" \
    -b "$BS" -lr "$LR" --total-epochs "$EPOCHS" --warmup-epochs "$WARMUP" -qs "$QUEUE" -j "$WORKERS" \
    "${EXTRA[@]}" --save-freq "$SAVE_FREQ" --output-dir "$OUT" "${RESUME[@]}" "${TL[@]}" "$@" 2>&1 | tee -a "$OUT/stdout.txt"
fi
if [ ! -f "$OUT/DONE" ]; then
  echo ">>> $NAME stopped before $EPOCHS epochs (time limit). Re-run the same command to resume."
  exit 0
fi

rm -f "$OUT/checkpoint_last.pth.tar"   # final numbered checkpoint is kept; frees ~350 MB per run
if [ ! -f "$OUT/linear_probe.json" ]; then
  LAST=$(ls "$OUT"/checkpoint_0*.pth.tar | sort | tail -1)
  python tools/export_backbone.py "$LAST" "$OUT/r18_backbone.pth"
  python tools/export_backbone.py "$LAST" "$OUT/r18_backbone_d2.pkl" --d2 --scale 0.25
  if [ "$LIN_MODE" = "cached" ] || [ "$LIN_MODE" = "both" ]; then
    NAME_JSON=linear_probe.json
    [ "$LIN_MODE" = "both" ] && NAME_JSON=linear_probe_cached.json
    python tools/linear_probe.py "$DATA" "$OUT/r18_backbone.pth" --cached --epochs "$LIN_EPOCHS" \
      --out-dir "$OUT" --out-name "$NAME_JSON" -j "$WORKERS" 2>&1 | tee "$OUT/${NAME_JSON%.json}.txt"
  fi
  if [ "$LIN_MODE" = "aug" ] || [ "$LIN_MODE" = "both" ]; then
    NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
    torchrun --nproc_per_node "$NGPU" --master_port $((${PORT:-23456} + 1)) tools/linear_probe.py "$DATA" \
      "$OUT/r18_backbone.pth" --epochs "$LIN_EPOCHS" --out-dir "$OUT" -j "$WORKERS" 2>&1 | tee "$OUT/linear_probe.txt"
  fi
fi
cat "$OUT/linear_probe.json" | python -c "import json,sys; r=json.load(sys.stdin); print('$NAME', r['protocol'], 'top1', r['final_top1'])"
