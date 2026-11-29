# Running the experiments in tmux

Everything runs on the Linux GPU machine, from the repo root (the `pcd/` folder).

## 1. Copy the repo to the GPU machine
```bash
scp -r pcd user@gpu-host:~/pcd       # or rsync / git
ssh user@gpu-host
cd ~/pcd
```
If you copied from Windows, strip Windows line endings once (harmless otherwise):
```bash
sed -i 's/\r$//' tmux/*.sh tmux/config.env scripts/*.sh
```

## 2. Edit `tmux/config.env`
At minimum set `DATA` (ImageNet-100 folder) and, if it does not exist yet, `IMAGENET_ROOT` (full ImageNet, used to
build ImageNet-100 on the first run). Set `ENV_ACTIVATE` if your CUDA PyTorch lives in a venv/conda env.
Default runs: `pcd` (baseline), `pcd_region` (region loss), `pcd_region_k1` (k=1 control), seed 0, on a fast
schedule: 20 pre-training epochs (2 warm-up) and a 50-epoch cached linear probe. For paper-like numbers use
`EPOCHS=100 WARMUP=10 LIN_MODE=aug LIN_EPOCHS=100`.

## 3. Start
```bash
bash tmux/start.sh
```
The job runs one-time setup (deps, teacher checkpoint, ImageNet-100) if needed, then the CPU loss tests, then each
preset in turn (pre-train, export backbone, linear probe), then prints a results table.

Session windows: `0 train` (the job), `1 gpu` (nvidia-smi), `2 log` (follows the current run's training log).

| Action | Keys / command |
|---|---|
| detach (job keeps running, safe to close SSH) | `Ctrl-b` then `d` |
| re-attach | `tmux attach -t pcd` |
| switch window | `Ctrl-b` then `0` / `1` / `2` |
| scroll back in a window | `Ctrl-b` then `[`, arrows/PgUp, `q` to leave |
| progress without attaching | `bash tmux/status.sh` |
| stop everything | `bash tmux/stop.sh` |
| resume after stop / crash / reboot | `bash tmux/start.sh` (finished runs are skipped, unfinished ones resume) |

## Outputs
* `tmux/logs/latest.log` – the whole job's log (setup, tests, every run, final table).
* `runs/<preset>_e<epochs>_s<seed>/` – per run: `stdout.txt`, checkpoints, `linear_probe.json`.
* Results table any time: `python tools/summarize_runs.py runs`.

Tips: for a smoke run set `EPOCHS=2`; for error bars set `SEEDS="0 1 2"`.
