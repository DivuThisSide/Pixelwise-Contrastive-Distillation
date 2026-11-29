#!/usr/bin/env bash
# Start the experiments in a detached tmux session, so they survive SSH disconnects.
#   bash tmux/start.sh            # start (or resume) and attach
#   bash tmux/start.sh --no-attach
# Windows in the session:  train (the job) | gpu (nvidia-smi) | log (follows the current run's stdout)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/config.env"
command -v tmux >/dev/null || { echo "tmux not installed (sudo apt install tmux)"; exit 1; }

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session '$SESSION' already running: tmux attach -t $SESSION   (stop it first with bash tmux/stop.sh)"
  exit 1
fi

tmux new-session -d -s "$SESSION" -n train -c "$HERE/.."
tmux send-keys -t "$SESSION:train" "bash '$HERE/job.sh'; echo; echo '[job finished - press Enter to close]'; read" C-m
tmux new-window -t "$SESSION" -n gpu "watch -n 5 nvidia-smi"
# follow the newest run's stdout.txt, switching when a new run starts
tmux new-window -t "$SESSION" -n log -c "$HERE/.." \
  "while true; do f=\$(ls -t ${RUNS_DIR}/*/stdout.txt 2>/dev/null | head -1); \
   if [ -n \"\$f\" ]; then echo \"--- \$f\"; timeout 300 tail -n 20 -F \"\$f\"; else sleep 10; fi; done"
tmux select-window -t "$SESSION:train"

echo "started tmux session '$SESSION'  (job log: tmux/logs/latest.log)"
echo "  attach:  tmux attach -t $SESSION     detach: Ctrl-b d     switch windows: Ctrl-b 0/1/2"
echo "  status:  bash tmux/status.sh         stop:   bash tmux/stop.sh"
[ "${1:-}" = "--no-attach" ] || [ -n "${TMUX:-}" ] || exec tmux attach -t "$SESSION"
