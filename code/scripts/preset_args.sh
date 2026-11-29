#!/usr/bin/env bash
# Print the main_pcd.py args of a preset from scripts/presets.txt, with {delta} filled in.
#   bash scripts/preset_args.sh dn_full [DELTA]
# DELTA defaults to $DELTA, else the pixel_queue p99 in $RUNS_DIR/fn_calibration.json.
set -euo pipefail
cd "$(dirname "$0")/.."
name=${1:?preset name}
line=$(grep -E "^${name}[[:space:]]*\|" scripts/presets.txt || true)
[ -n "$line" ] || { echo "unknown preset: $name (see scripts/presets.txt)" >&2; exit 1; }
args=$(echo "${line#*|}" | xargs)
if [[ "$args" == *"{delta}"* ]]; then
  delta=${2:-${DELTA:-}}
  if [ -z "$delta" ]; then
    calib=${RUNS_DIR:-runs}/fn_calibration.json
    [ -f "$calib" ] || { echo "$name needs DELTA: run tools/calibrate_fn.py --out $calib first" >&2; exit 1; }
    delta=$(python -c "import json; print(json.load(open('$calib'))['pixel_queue']['quantiles']['p99'])")
  fi
  args=${args//\{delta\}/$delta}
fi
echo "$args"
