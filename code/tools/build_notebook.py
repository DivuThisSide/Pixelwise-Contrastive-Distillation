#!/usr/bin/env python
"""Build a self-contained Colab/Kaggle notebook that embeds this repo (git bundle, all branches).

    python tools/build_notebook.py ../../pcd_colab_kaggle.ipynb
"""
import base64
import json
import os
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = sys.argv[1] if len(sys.argv) > 1 else "pcd_colab_kaggle.ipynb"

with tempfile.TemporaryDirectory() as d:
    bundle = os.path.join(d, "pcd.bundle")
    subprocess.run(["git", "-C", REPO, "bundle", "create", bundle, "--all"], check=True, capture_output=True)
    b64 = base64.b64encode(open(bundle, "rb").read()).decode()
head = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "pcd-dn"], capture_output=True, text=True).stdout.strip()

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md(f"""
# PCD reproduction (with MHSA) + PCD-DN — Colab / Kaggle runner

Embedded code: branch `pcd-dn` @ `{head}` (contains the paper reproduction with the restored MHSA module and the
PCD-DN novelty; all PCD-DN switches off = vanilla PCD).

**Kaggle (recommended: 2x T4, 4 CPUs, 30 GPU-h/week)**
1. Settings → Accelerator **GPU T4 x2**, Internet **on** (needs a phone-verified account).
2. *Save Version → Save & Run All (Commit)* runs unattended for up to 12 h; `/kaggle/working/runs` is kept as output.
3. To continue next session: *Add Input → Your Work →* this notebook's previous version, then commit again.
   Finished runs are skipped, unfinished ones resume from their last epoch.

**Colab**
1. Runtime → Change runtime type → **T4 GPU** (or A100/L4 with Pro). Run all; authorise Google Drive.
2. Runs and the prepared dataset are kept in `MyDrive/pcd`. After a disconnect, just *Run all* again to resume.
   Free Colab has 2 CPUs, so data loading is the bottleneck — Kaggle is ~2x faster.

**Slurm cluster (e.g. the institute RTX 6000 Ada cluster)** — do not run this notebook on a login node. Use the
batch scripts of the embedded repo instead (same code, same presets): `scripts/slurm_setup.sbatch` once, then
`sbatch scripts/slurm_pcd.sbatch <preset> [seed]` per run (see the repo README).

**Protocol** (paper Sec. 3.2 / 4.1, scaled to ImageNet-100): 100 epochs, 10 warm-up epochs, LARS, base lr 1.0 x
batch/256, wd 1e-5, queue 65536, tau 0.2, MHSA (8x64, no position encoding), same-view pixel pairing; linear probe
= nesterov SGD, 100 epochs, base lr 0.2 x batch/256, RandomResizedCrop+flip, single center crop. Report the
final-epoch top-1 (not the best over evaluations), mean +- std over seeds.
""")

code("""
# ===================== configuration =====================
# presets (name -> main_pcd.py args) live in scripts/presets.txt of the embedded repo:
#   pcd, pcd_nomhsa, pcd_cross | dn_full | leave-one-out: dn_intra_fn, dn_pixq_fn, dn_pixq_intra
#   | single components: dn_pixq, dn_intra, dn_fn, dn_bothq | dn_full_fnq (filter on queue negatives only)
RUNS = ["pcd", "dn_full", "dn_intra_fn", "dn_pixq_fn", "dn_pixq_intra"]  # executed in order; finished runs skipped
SEEDS = [0]                 # add 1, 2 for repeats; the 0.2-pt PCD vs PCD-DN gap is below 1 s.e. (~0.6 pt)
EPOCHS = 100                # paper: 100 (run dir names include it, so 50-epoch runs are never mixed in)
WARMUP = 10                 # paper: 10
LIN_MODE = "aug"            # "aug" = paper protocol (~1-2 h/run); "cached" = fast proxy; "both"
SESSION_BUDGET_HOURS = 11.0 # Kaggle/Colab: stop cleanly before the ~12 h platform limit (ignored locally)
FN_DELTA = None             # None = pixel_queue p99 from the calibration cell
CACHE_DATA_ON_DRIVE = True  # Colab only: keep a tar of the prepared dataset (~4 GB) on Drive
""")

code("""
import os, sys, time, glob, shutil, subprocess, base64, json
T0 = time.time()
ON_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
ON_COLAB = not ON_KAGGLE and ("COLAB_RELEASE_TAG" in os.environ or os.path.exists("/content"))
if ON_KAGGLE:
    RUNS_DIR, DATA, CODE = "/kaggle/working/runs", "/tmp/imagenet100", "/tmp/pcd"
    os.makedirs(RUNS_DIR, exist_ok=True)
    for prev in glob.glob("/kaggle/input/*/runs") + glob.glob("/kaggle/input/*/*/runs"):  # previous version output
        for d in os.listdir(prev):
            if not os.path.exists(f"{RUNS_DIR}/{d}"):
                shutil.copytree(f"{prev}/{d}", f"{RUNS_DIR}/{d}"); print("restored", d, "from", prev)
elif ON_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    RUNS_DIR, DATA, CODE = "/content/drive/MyDrive/pcd/runs", "/content/imagenet100", "/content/pcd"
else:
    RUNS_DIR, DATA, CODE = os.path.abspath("runs"), os.path.abspath("imagenet100"), os.path.abspath("pcd")
os.makedirs(RUNS_DIR, exist_ok=True)
print("kaggle" if ON_KAGGLE else "colab" if ON_COLAB else "local", "| runs:", RUNS_DIR, "| cpus:", os.cpu_count())
!nvidia-smi --query-gpu=name,memory.total --format=csv
""")

code(f"""
# unpack the embedded repository (git bundle with all branches)
BUNDLE_B64 = "{b64}"
open("/tmp/pcd.bundle", "wb").write(base64.b64decode(BUNDLE_B64))
shutil.rmtree(CODE, ignore_errors=True)
!git clone -q -b pcd-dn /tmp/pcd.bundle {{CODE}} && git -C {{CODE}} log --oneline -4
""")

code("""
!pip -q install timm loguru huggingface_hub pyarrow
%cd {CODE}
!python tests/smoke_test.py 2>&1 | grep -E "ok|PASS|Error"
!python tests/test_pcd_dn.py 2>&1 | grep -E "PASS|Error"
os.makedirs("ckpt", exist_ok=True)
if not os.path.exists("ckpt/r-50-1000ep.pth.tar"):  # MoCo v3 ResNet-50, 1000 ep (paper's teacher), 273 MB
    !wget -q -O ckpt/r-50-1000ep.pth.tar https://dl.fbaipublicfiles.com/moco-v3/r-50-1000ep/r-50-1000ep.pth.tar
!ls -la ckpt
""")

code("""
# ImageNet-100 (CMC classes) from Hugging Face, re-encoded at 256 px short side (~15 GB download, ~4 GB on disk)
TAR = "/content/drive/MyDrive/pcd/imagenet100_256.tar"
def n_images(split):
    return sum(x.endswith(".jpg") for _, _, f in os.walk(f"{DATA}/{split}") for x in f)
if n_images("train") < 126689:
    if ON_COLAB and CACHE_DATA_ON_DRIVE and os.path.exists(TAR):
        !tar -xf {TAR} -C /content
    else:
        cache = "/tmp/hf_cache"
        !python tools/prepare_hf_imagenet100.py {DATA} --cache-dir {cache} --workers {os.cpu_count()}
        shutil.rmtree(cache, ignore_errors=True)
        if ON_COLAB and CACHE_DATA_ON_DRIVE:
            !tar -cf {TAR} -C /content imagenet100
print("train images:", n_images("train"), "| val images:", n_images("val"))
""")

md("""
### Calibrate the false-negative threshold (once, ~5 min)
Teacher-only statistics, independent of the student. By default `FN_DELTA` = `pixel_queue` p99 (removes ~1% of
queue negatives). Check `intra_far`: on ImageNet-100 that threshold removes ~43% of far intra-image negatives, which
is why `dn_full_fnq` (filter applied to queue negatives only) exists.
""")

code("""
calib = f"{RUNS_DIR}/fn_calibration.json"
if not os.path.exists(calib):
    !python tools/calibrate_fn.py {DATA} --teacher-ckpt ckpt/r-50-1000ep.pth.tar --images 8192 --out {calib}
else:
    print(json.dumps(json.load(open(calib)), indent=1))
""")

code("""
import torch
NGPU = torch.cuda.device_count()
BS = 128 * NGPU          # 128 per 16 GB GPU; lr is scaled linearly (base 1.0 x BS/256)
if FN_DELTA is None and os.path.exists(calib):
    FN_DELTA = json.load(open(calib))["pixel_queue"]["quantiles"]["p99"]
print("FN_DELTA =", FN_DELTA)
LIMITED = ON_KAGGLE or ON_COLAB

def run(name, seed):
    env = dict(os.environ, RUNS_DIR=RUNS_DIR, **({"DELTA": str(FN_DELTA)} if FN_DELTA is not None else {}))
    args = subprocess.run(["bash", "scripts/preset_args.sh", name], env=env, capture_output=True, text=True)
    assert args.returncode == 0, args.stderr
    args = args.stdout.strip()
    run_name = f"{name}_e{EPOCHS}_s{seed}"
    remaining = SESSION_BUDGET_HOURS - (time.time() - T0) / 3600
    if LIMITED and remaining < 1.0:
        print(f"session budget exhausted, skipping {run_name} (re-run next session)"); return False
    env.update(DATA=DATA, NAME=run_name, EPOCHS=str(EPOCHS), WARMUP=str(WARMUP), BS=str(BS), LIN_MODE=LIN_MODE,
               SEED=str(seed), SAVE_FREQ=str(EPOCHS), WORKERS=str(os.cpu_count()))
    if LIMITED:
        env["TIME_LIMIT"] = f"{remaining - 0.4:.2f}"
    print(f"===== {run_name}: {args or '(vanilla PCD)'} | BS={BS}" + (f" | {remaining:.1f} h left" if LIMITED else ""))
    p = subprocess.Popen(["bash", "scripts/run_pcd.sh", *args.split(), "--print-freq", "100"], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        if "Sequential(" not in line:
            print(line, end="")
    return p.wait() == 0

ok = True
for seed in SEEDS:
    for name in RUNS:
        if not (ok := run(name, seed)):
            break
    if not ok:
        break
""")

code("""
# final-epoch linear-probe top-1 per config, mean +- std over seeds
!python tools/summarize_runs.py {RUNS_DIR}
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3", "display_name": "Python 3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):  # ipynb stores source as a list of lines
    c["id"] = f"cell-{i}"
    c["source"] = [l + "\n" for l in c["source"].split("\n")]
    c["source"][-1] = c["source"][-1].rstrip("\n")
json.dump(nb, open(out, "w"), indent=1)
print(f"wrote {out} ({os.path.getsize(out) / 1e3:.0f} kB, bundle {len(b64) / 1e3:.0f} kB, pcd-dn @ {head})")
