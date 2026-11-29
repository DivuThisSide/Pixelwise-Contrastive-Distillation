#!/usr/bin/env bash
# Sequential grid of presets from scripts/presets.txt (each run = pre-train + export + linear probe).
#   DATA=/data/imagenet100 bash scripts/run_pcd_dn_ablation.sh [preset names...]
# Presets with {delta} need a calibrated threshold: DELTA=... or $RUNS_DIR/fn_calibration.json from
#   python tools/calibrate_fn.py $DATA --out $RUNS_DIR/fn_calibration.json
# Run directories are named <preset>_e<EPOCHS>_s<SEED> so runs with different schedules / seeds never mix.
set -euo pipefail
cd "$(dirname "$0")/.."
EPOCHS=${EPOCHS:-100}
SEED=${SEED:-0}
ORDER=(pcd dn_full dn_intra_fn dn_pixq_fn dn_pixq_intra pcd_nomhsa)
[ $# -gt 0 ] && ORDER=("$@")

for name in "${ORDER[@]}"; do
  args=$(bash scripts/preset_args.sh "$name")
  echo "=== $name: ${args:-(vanilla PCD)}"
  # shellcheck disable=SC2086
  NAME=${name}_e${EPOCHS}_s${SEED} EPOCHS=$EPOCHS SEED=$SEED bash scripts/run_pcd.sh $args
done
python tools/summarize_runs.py "${RUNS_DIR:-runs}"
