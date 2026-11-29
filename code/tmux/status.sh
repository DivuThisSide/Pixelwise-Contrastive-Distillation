#!/usr/bin/env bash
# Progress of every run without attaching:  bash tmux/status.sh
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/.."
# shellcheck disable=SC1091
source "$HERE/config.env"
tmux has-session -t "$SESSION" 2>/dev/null && echo "tmux session '$SESSION': running" || echo "tmux session '$SESSION': not running"
echo
for d in "$RUNS_DIR"/*/; do
  [ -d "$d" ] || continue
  name=$(basename "$d")
  if [ -f "$d/linear_probe.json" ]; then state="done  top1=$(python -c "import json;print(json.load(open('$d/linear_probe.json'))['final_top1'])" 2>/dev/null)"
  elif [ -f "$d/DONE" ]; then state="pretrained, linear probe pending"
  else state="training: $(grep -a -o 'epoch: \[[0-9]*/[0-9]*\]' "$d/stdout.txt" 2>/dev/null | tail -1)"
  fi
  printf "%-28s %s\n" "$name" "$state"
done
echo
[ -e "$HERE/logs/latest.log" ] && { echo "--- last lines of tmux/logs/latest.log"; tail -n 5 "$HERE/logs/latest.log"; }
