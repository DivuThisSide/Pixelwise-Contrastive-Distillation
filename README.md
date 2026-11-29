# Pixelwise Contrastive Distillation (PCD) — reproduction and extensions

PyTorch reproduction of [Pixel-Wise Contrastive Distillation](https://arxiv.org/abs/2211.00218) (MoCo v3 ResNet-50
teacher -> ResNet-18 student, ImageNet-100) plus three project novelties: dense negatives (PCD-DN), region-level
contrast (PCD-R) and cross-attention distillation with CKA diagnostics. Details of every flag are in
[`code/README.md`](code/README.md).

## Repository layout
```
code/                  all source (run everything from inside this folder)
  main_pcd.py          distillation entry point
  pcd/                 package: PCD loss, MHSA, cross-attention, backbones, teachers
  scripts/             run_pcd.sh, presets.txt, Slurm (slurm_*.sbatch), setup_gpu.sh
  tools/               ImageNet-100 prep, linear probe, FN calibration, CKA, notebook builders
  tests/               CPU smoke tests
  tmux/                tmux job runner for a single multi-GPU box
  runners/             Colab/Kaggle runner scripts (converted from notebooks)
  requirements.txt
analysis/feature_maps/ feature-map / linear-probe figure scripts and outputs
docs/                  novelty proposals and notes
results/               logs, linear-probe results, exported backbones
  pcd_base_model/  dense_negatives_dn/  region_level_pcd/  cross_attention_cka/  ablations/ (A2, A3, A4)
```

## Hardware used / supported
| Platform | GPUs | Notes |
|---|---|---|
| **Google Colab** | 1x T4 (A100/L4 with Pro) | 2 CPUs: data loading is the bottleneck; runs + dataset cached in Google Drive (`MyDrive/pcd`); re-run to resume after a disconnect |
| **Kaggle** | 2x T4 (16 GB each), 4 CPUs, 30 GPU-h/week | commits run up to 12 h; `/kaggle/working/runs` is kept as output; roughly 2x faster than free Colab |
| **Slurm cluster** | **1x NVIDIA RTX 6000 Ada**, up to 40 CPUs, 24 h per job | jobs stop cleanly before 24 h and resubmit themselves; never compute on the login node |

Runs share fp16/bf16 AMP, a time budget and auto-resume. Batch size, precision and image resolution differ between
platforms (128 per 16 GB GPU on Colab/Kaggle, 256 global on the cluster), so only compare variants trained on the
same platform.

## Setup (all platforms)
Requirements: Python 3.11, CUDA GPU, ~15 GB download / ~4 GB disk for ImageNet-100 (256 px) or the full ImageNet
for the original-resolution version.

```bash
cd code
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python tests/smoke_test.py && python tests/test_pcd_dn.py && python tests/test_xattn.py   # CPU checks

mkdir -p ckpt                                      # MoCo v3 ResNet-50 (1000 ep) teacher, 273 MB
wget -O ckpt/r-50-1000ep.pth.tar https://dl.fbaipublicfiles.com/moco-v3/r-50-1000ep/r-50-1000ep.pth.tar

# ImageNet-100 (CMC classes), either from Hugging Face (no ImageNet needed) ...
python tools/prepare_hf_imagenet100.py ~/imagenet100 --cache-dir /tmp/hf_cache --workers 8
# ... or from a local ImageNet copy
python tools/make_imagenet100.py /data/imagenet ~/imagenet100

python tools/calibrate_fn.py ~/imagenet100 --teacher-ckpt ckpt/r-50-1000ep.pth.tar --images 8192 --out runs/fn_calibration.json
```
`scripts/setup_gpu.sh [IMAGENET_ROOT] [IMAGENET100_DST]` does the dependency, teacher, smoke-test and dataset steps
in one go on a GPU box.

### Run one preset (any machine with a GPU)
Presets (paper reproduction, PCD-DN, ablations, region, cross-attention) live in `code/scripts/presets.txt`.
```bash
cd code
DATA=~/imagenet100 NAME=pcd_e100_s0 EPOCHS=100 WARMUP=10 BS=256 bash scripts/run_pcd.sh
DATA=~/imagenet100 bash scripts/run_pcd_dn_ablation.sh pcd dn_full          # several presets in sequence
python tools/summarize_runs.py runs                                          # final-epoch linear-probe top-1
```

### Slurm cluster (RTX 6000 Ada, 1 GPU)
```bash
cd code && mkdir -p slurm_logs
sbatch scripts/slurm_setup.sbatch                       # once: conda/venv env, teacher, ImageNet-100
sbatch scripts/slurm_all.sbatch pcd pcd_nomhsa pcd_xattn   # one chained job running presets in order (auto-resubmits)
sbatch scripts/slurm_pcd.sbatch dn_full 0                # or a single preset + seed
squeue -u $USER
```
Env overrides: `PCD_ENV` (python env prefix, default `~/pcd_env`), `DATA`, `RUNS_DIR`, `EPOCHS`, `BS`, `LIN_MODE`.

### Colab / Kaggle
`code/runners/run_pcd_dn_colab_kaggle.py` (PCD + PCD-DN) and `code/runners/run_xattn_colab_kaggle.py`
(cross-attention + CKA) are the former notebooks as plain scripts with `# %%` cells. Paste them into a notebook (or
upload as a script), pick a GPU runtime, enable Internet, and run all. They clone this repo, install dependencies,
download the data and teacher, train, and resume where they stopped. Set `RUNS`, `SEEDS`, `EPOCHS`, `LIN_MODE`
at the top of each file.
- Kaggle: Settings -> Accelerator **GPU T4 x2**, Internet on; Save Version -> Save & Run All (Commit).
- Colab: Runtime -> **T4 GPU**; authorise Google Drive when asked.

### tmux (multi-GPU workstation)
`code/tmux/README.md`: `start.sh` / `status.sh` / `stop.sh` run a resumable queue in a detached tmux session.

## Results
Final-epoch / cached center-crop linear-probe top-1 on ImageNet-100 is stored per run in
`results/*/linear_probe.json`; training logs in `train_log.txt` / `stdout.txt`. Run folders also hold the exported
ResNet-18 backbone (`r18_backbone.pth`, detectron2 format `r18_backbone_d2.pkl`). Full checkpoints (>300 MB) are not
tracked.
