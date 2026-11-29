"""Converted from pcd_xattn.ipynb. Cell markers (# %%) work in VS Code / Spyder / PyCharm.
The notebook embedded the whole repo as a base64 git bundle; this script uses the repo in this folder instead
(or clones it on Kaggle/Colab).
Models: all taken from the original PCD paper (ICCV 2023): MoCo v3 ResNet-50 teacher (frozen) -> ResNet-18 student.
Hardware: Google Colab (1x T4), Kaggle (2x T4), Slurm cluster (1x RTX 6000 Ada).
"""

# %% [markdown]
# # Cross-attention distillation — does the student *learn* from the teacher, or just *peek*?
#
# Embedded code: branch `pcd-dn` @ `3d55e9d` (PCD reproduction + cross-attention study; `pcd/cross_attn.py`).
#
# **The question.** PCD's student and teacher only meet inside the loss. Here the student gets a decoder-style
# cross-attention block (queries = student pixel tokens, keys/values = the teacher's *raw backbone* map) right before
# the loss, while the loss target stays the SpatialAdaptor output *t*. The block is thrown away for fine-tuning, so the
# question is whether the **backbone** became more teacher-like, or whether the alignment lives only in the discarded
# block (shortcut / exposure bias).
#
# | variant (preset) | student pipeline before the loss |
# |---|---|
# | `pcd_nomhsa` | backbone → head (no attention) |
# | `pcd` | backbone → head → self-attention (original PCD) |
# | `pcd_xattn` | backbone → head → self-attention → **cross-attention to the teacher** |
# | `pcd_xattn_leak` *(optional)* | as above but k/v = the target *t* itself — positive control: copying is trivial |
# | `pcd_xattn_drop` *(optional)* | 50% of samples skip the cross-attention in training — anti-shortcut variant |
# | `pcd_xattn_nomhsa` *(optional)* | cross-attention replaces self-attention |
#
# **What is measured** (on ImageNet-100 *val*, never used for training):
# 1. **Linear CKA** of each student stage vs the teacher, pixel- and image-level (`tools/cka_analysis.py`).
#    Headline: CKA(backbone) across variants, and *final stage − backbone* (alignment that is thrown away).
# 2. **Fresh-block control** (`tools/xattn_control.py`): freeze a trained student, attach a *new* cross-attention
#    block, train only it — how fast does it reach the trained block's loss? Run on the `pcd_xattn` **and** `pcd` backbones.
# 3. `xattn_ratio` during training (how much the block adds) and the linear probe of each backbone.
#
# **Where to run.** Colab (T4, runs + data kept in Drive, auto-resume) or Kaggle (2× T4, 12 h commits). On the institute
# Slurm cluster do **not** run this notebook on the login node: use `sbatch scripts/slurm_all.sbatch pcd pcd_nomhsa
# pcd_xattn` (it runs the same analyses), then copy `runs/` back and use this notebook with `TRAIN = ANALYZE = False`
# just for the figures. All variants of one comparison must come from the same platform (batch size / precision /
# image resolution differ between platforms).

# %%
# ===================== configuration =====================
RUNS = ["pcd_nomhsa", "pcd", "pcd_xattn"]   # the three CKA variants (proposal); optional extras:
# RUNS += ["pcd_xattn_leak", "pcd_xattn_drop", "pcd_xattn_nomhsa"]
SEED = 0
EPOCHS = 20                  # quick schedule (paper: 100). All variants must share it; run dirs are <preset>_e<EPOCHS>_s<SEED>
WARMUP = 2                   # 10% of EPOCHS, as in the paper (10 of 100)
TRAIN = True                 # False: skip training (e.g. results copied from the cluster)
ANALYZE = True               # CKA + fresh-block control on finished runs (needs GPU, data, teacher, checkpoints)
CONTROL_STEPS = 1000         # fresh-block training steps per control
LIN_MODE = "cached"          # fast proxy probe (minutes); "aug" = paper protocol (hours); the probe is only a sanity check here
SESSION_BUDGET_HOURS = 11.0  # Kaggle/Colab: stop cleanly before the platform limit; re-run to resume
RESULTS_DIR = None           # None = this platform's runs dir; or a folder with runs copied from elsewhere
CACHE_DATA_ON_DRIVE = True   # Colab: keep a tar of the prepared dataset on Drive

# %%
import os, sys, time, glob, shutil, subprocess, json

def sh(cmd, check=True):
    """Run a shell command (replaces the notebook's `!cmd` magic)."""
    print("$", cmd, flush=True)
    return subprocess.run(cmd, shell=True, check=check)

try:
    from IPython.display import display
except ImportError:  # plain-python run: save figures instead of showing them
    def display(fig, _n=[0]):
        _n[0] += 1
        fig.savefig(f"figure_{_n[0]}.png", dpi=150, bbox_inches="tight")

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
RUNS_DIR = os.path.abspath(RESULTS_DIR) if RESULTS_DIR else RUNS_DIR
os.makedirs(RUNS_DIR, exist_ok=True)
LIMITED = ON_KAGGLE or ON_COLAB
if LIN_MODE is None:
    LIN_MODE = "aug" if os.cpu_count() >= 16 else "cached"
NEED_GPU = TRAIN or ANALYZE
print("kaggle" if ON_KAGGLE else "colab" if ON_COLAB else "local", "| runs:", RUNS_DIR, "| cpus:", os.cpu_count(),
      "| linear probe:", LIN_MODE)
if NEED_GPU:
    sh(f'''nvidia-smi --query-gpu=name,memory.total --format=csv''', check=False)

# %% locate code
# Locate the project code. On Kaggle/Colab the repo is cloned; locally this file lives in <repo>/code/runners/.
REPO_URL = "https://github.com/DivuThisSide/Pixelwise-Contrastive-Distillation"
BRANCH = "main"
if ON_KAGGLE or ON_COLAB:
    shutil.rmtree("/tmp/pcd_repo", ignore_errors=True)
    sh(f"git clone -q -b {BRANCH} {REPO_URL} /tmp/pcd_repo")
    CODE = "/tmp/pcd_repo/code"
else:
    CODE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.chdir(CODE)

sys.path.insert(0, os.path.join(CODE, "tools"))

# %%
sh(f'''pip -q install timm loguru huggingface_hub pyarrow''')
if NEED_GPU:
    sh(f'''python tests/test_xattn.py 2>&1 | grep -E "ok|PASS|Error"''', check=False)
    os.makedirs("ckpt", exist_ok=True)
    if not os.path.exists("ckpt/r-50-1000ep.pth.tar"):  # MoCo v3 ResNet-50, 1000 ep (paper's teacher), 273 MB
        sh(f'''wget -q -O ckpt/r-50-1000ep.pth.tar https://dl.fbaipublicfiles.com/moco-v3/r-50-1000ep/r-50-1000ep.pth.tar''')

# %%
# ImageNet-100 (CMC classes) from Hugging Face, re-encoded at 256 px short side (~15 GB download, ~4 GB on disk)
TAR = "/content/drive/MyDrive/pcd/imagenet100_256.tar"
def n_images(split):
    return sum(x.endswith(".jpg") for _, _, f in os.walk(f"{DATA}/{split}") for x in f)
if NEED_GPU and n_images("train") < 126689:
    if ON_COLAB and CACHE_DATA_ON_DRIVE and os.path.exists(TAR):
        sh(f'''tar -xf {TAR} -C /content''')
    else:
        cache = "/tmp/hf_cache"
        sh(f'''python tools/prepare_hf_imagenet100.py {DATA} --cache-dir {cache} --workers {os.cpu_count()}''')
        shutil.rmtree(cache, ignore_errors=True)
        if ON_COLAB and CACHE_DATA_ON_DRIVE:
            sh(f'''tar -cf {TAR} -C /content imagenet100''')
if NEED_GPU:
    print("train images:", n_images("train"), "| val images:", n_images("val"))

# %% [markdown]
# ## 1. Train the variants
# Each run = pre-training (`EPOCHS`) + backbone export + linear probe. Finished runs are skipped, unfinished ones
# resume from their last epoch (re-run the notebook after a disconnect). The log shows `xattn_ratio` for cross-attention
# runs: ||cross-attention branch|| / ||input|| (0 at the start: the block is zero-initialised = vanilla PCD).

# %%
import torch
NGPU = max(torch.cuda.device_count(), 1)
BS = 128 * NGPU          # 128 per 16 GB GPU; lr is scaled linearly (base 1.0 x BS/256)

def run(name):
    env = dict(os.environ, RUNS_DIR=RUNS_DIR)
    args = subprocess.run(["bash", "scripts/preset_args.sh", name], env=env, capture_output=True, text=True)
    assert args.returncode == 0, args.stderr
    args = args.stdout.strip()
    run_name = f"{name}_e{EPOCHS}_s{SEED}"
    remaining = SESSION_BUDGET_HOURS - (time.time() - T0) / 3600
    if LIMITED and remaining < 1.0:
        print(f"session budget exhausted, skipping {run_name} (re-run next session)"); return False
    env.update(DATA=DATA, NAME=run_name, EPOCHS=str(EPOCHS), WARMUP=str(WARMUP), BS=str(BS), LIN_MODE=LIN_MODE,
               SEED=str(SEED), SAVE_FREQ=str(EPOCHS), WORKERS=str(os.cpu_count()))
    if LIMITED:
        env["TIME_LIMIT"] = f"{remaining - 0.6:.2f}"
    print(f"===== {run_name}: {args or '(vanilla PCD)'} | BS={BS}" + (f" | {remaining:.1f} h left" if LIMITED else ""))
    p = subprocess.Popen(["bash", "scripts/run_pcd.sh", *args.split(), "--print-freq", "100"], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        if "Sequential(" not in line:
            print(line, end="")
    return p.wait() == 0 and os.path.exists(f"{RUNS_DIR}/{run_name}/linear_probe.json")

if TRAIN:
    for name in RUNS:
        if not run(name):
            print(f"{name} not finished yet: re-run the notebook to resume"); break

# %% [markdown]
# ## 2. Diagnostics: CKA + fresh-block control
# `scripts/run_analyses.sh` runs on whatever has finished: CKA needs `pcd` and `pcd_xattn`
# (plus every other finished variant), the control runs on each cross-attention run and on the `pcd` backbone.
# CKA takes minutes; each control takes about `CONTROL_STEPS` training steps of the small block.

# %%
if ANALYZE:
    env = dict(os.environ, DATA=DATA, RUNS_DIR=RUNS_DIR, EPOCHS=str(EPOCHS), SEED=str(SEED),
               WORKERS=str(os.cpu_count()), CONTROL_STEPS=str(CONTROL_STEPS), TEACHER="ckpt/r-50-1000ep.pth.tar")
    p = subprocess.Popen(["bash", "scripts/run_analyses.sh"], env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        if "keys matched" not in line:
            print(line, end="")
    print("exit code", p.wait())

# %% [markdown]
# ## 3. Results
# Every figure is printed next to its numbers. Variant colors are fixed (a variant keeps its color whatever subset
# of runs exists).

# %%
from IPython.display import display
import xattn_plots as xp
cka_files = xp.load_cka(RUNS_DIR)
if not cka_files:
    print("no CKA results yet (needs finished pcd and pcd_xattn runs, then the diagnostics cell)")
for name, cka in cka_files.items():
    print("=====", name)
    xp.print_cka(cka)
    display(xp.plot_cka(cka, "T_t", " (vs the loss target t)"))
    display(xp.plot_cka(cka, "T_raw", " (vs the teacher's backbone map)"))

# %%
ctl = xp.load_controls(RUNS_DIR)
if ctl:
    xp.print_controls(ctl)
    display(xp.plot_controls(ctl))
else:
    print("no fresh-block control results yet")
ratio = xp.load_ratio(RUNS_DIR)
if ratio:
    display(xp.plot_ratio(ratio))
xp.print_probe(RUNS_DIR)

# %% [markdown]
# ## 4. Reading the results
# * **Real learning:** CKA(backbone, teacher) of `pcd_xattn` is clearly above `pcd` (beyond the chunk error bars),
#   and the *final − backbone* gap is not much larger than for `pcd`.
# * **Shortcut / crutch:** the final (cross-attention) stage is far more teacher-like than for `pcd`, but the
#   backbone barely moves from `pcd` — the alignment lives in the block that is thrown away.
#   `pcd_xattn_leak` shows what an extreme shortcut looks like; `pcd_xattn_drop` tests whether forcing the student to
#   sometimes work without the block helps the backbone.
# * **Fresh-block control:** if a fresh block on the `pcd_xattn` backbone reaches the trained block's loss quickly,
#   and much faster than on the `pcd` backbone, the backbone itself carries teacher-compatible structure. If it is
#   equally fast on both, the gain is mostly "access to the teacher", not backbone learning.
# * `pcd_nomhsa` vs `pcd` reproduces the paper's MHSA ablation direction (Tab. 4) on this setup.
# * The linear probe is a sanity check, not the target of this study (the CKA comparison needs no fine-tuning).
# * One seed: treat differences within the CKA error bars as no difference; add `SEED = 1` runs to confirm.
