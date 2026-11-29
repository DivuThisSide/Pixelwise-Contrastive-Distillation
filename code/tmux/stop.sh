#!/usr/bin/env bash
# Stop the experiments: Ctrl-C to the job (checkpoint_last is kept), then close the session.
# Re-running bash tmux/start.sh resumes the interrupted run from its last saved checkpoint.
HERE="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/config.env"
tmux has-session -t "$SESSION" 2>/dev/null || { echo "no session '$SESSION'"; exit 0; }
tmux send-keys -t "$SESSION:train" C-c
sleep 5
tmux kill-session -t "$SESSION"
echo "stopped '$SESSION'"
