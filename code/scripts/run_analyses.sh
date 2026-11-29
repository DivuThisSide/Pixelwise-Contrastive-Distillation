#!/usr/bin/env bash
# Models: all taken from the original PCD paper (ICCV 2023): MoCo v3 ResNet-50 teacher (frozen) -> ResNet-18 student.
# Hardware: Google Colab (1x T4), Kaggle (2x T4), Slurm cluster (1x RTX 6000 Ada, 40 CPUs, 24 h per job).
# Cross-attention diagnostics on whatever runs have finished (cheap: minutes on 1 GPU). Re-run any time.
#   DATA=... RUNS_DIR=runs EPOCHS=100 SEED=0 bash scripts/run_analyses.sh
#   -> $RUNS_DIR/cka_e<EPOCHS>_s<SEED>.json  and  $RUNS_DIR/<run>/xattn_control.json
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DATA:?set DATA}"
RUNS_DIR=${RUNS_DIR:-runs}; EPOCHS=${EPOCHS:-100}; SEED=${SEED:-0}
TEACHER=${TEACHER:-ckpt/r-50-1000ep.pth.tar}; WORKERS=${WORKERS:-8}
done_run() { [ -f "$RUNS_DIR/${1}_e${EPOCHS}_s${SEED}/DONE" ] && ls "$RUNS_DIR/${1}_e${EPOCHS}_s${SEED}"/checkpoint_0*.pth.tar >/dev/null 2>&1; }

# CKA needs the self-attention baseline and at least one cross-attention run
if done_run pcd && done_run pcd_xattn; then
  RUNS=(); NEWEST=""
  for r in pcd_nomhsa pcd pcd_xattn pcd_xattn_leak pcd_xattn_drop pcd_xattn_nomhsa; do
    if done_run "$r"; then RUNS+=("$RUNS_DIR/${r}_e${EPOCHS}_s${SEED}"); NEWEST="$RUNS_DIR/${r}_e${EPOCHS}_s${SEED}/DONE"; fi
  done
  OUT="$RUNS_DIR/cka_e${EPOCHS}_s${SEED}.json"
  stale=0; [ -f "$OUT" ] || stale=1
  for d in "${RUNS[@]}"; do [ "$d/DONE" -nt "$OUT" ] && stale=1; done
  if [ "$stale" = 1 ]; then
    python tools/cka_analysis.py "$DATA" "${RUNS[@]}" --teacher-ckpt "$TEACHER" -j "$WORKERS" --out "$OUT" \
      2>&1 | tee "${OUT%.json}.txt"
  fi
fi
# fresh-block control: on every finished cross-attention run, and on the vanilla PCD backbone for reference
for r in pcd pcd_xattn pcd_xattn_leak pcd_xattn_drop pcd_xattn_nomhsa; do
  d="$RUNS_DIR/${r}_e${EPOCHS}_s${SEED}"
  if done_run "$r" && [ ! -f "$d/xattn_control.json" ]; then
    { [ "$r" = pcd ] && done_run pcd_xattn; } || [ "$r" != pcd ] || continue
    python tools/xattn_control.py "$DATA" "$d" --teacher-ckpt "$TEACHER" -j "$WORKERS" --steps "${CONTROL_STEPS:-2000}" -b "${CONTROL_BS:-128}" \
      --out "$d/xattn_control.json" \
      2>&1 | tee "$d/xattn_control.txt"
  fi
done
