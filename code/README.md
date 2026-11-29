# Pixel-Wise Contrastive Distillation
This is a PyTorch implementation of the [PCD paper](https://arxiv.org/abs/2211.00218).

<img width="888" alt="image" src="https://github.com/allo-rene/pcd/assets/52401315/f1a00dd3-5d3a-42f7-ad4c-e0273b3180f6">

```
@inproceedings{huang2023pixel,
  title={Pixel-Wise Contrastive Distillation},
  author={Huang, Junqiang and Guo, Zichao},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages={16359--16369},
  year={2023}
}
```

## Preparation
```
bash scripts/setup_gpu.sh /data/imagenet /data/imagenet100   # deps, MoCo v3 R50 teacher, smoke test, ImageNet-100
DATA=/data/imagenet100 NAME=pcd_baseline bash scripts/run_pcd.sh   # pre-train + export + linear probe
```
CPU-only checks: `python tests/smoke_test.py` and `python tests/test_pcd_dn.py`.

**Colab / Kaggle:** `python tools/build_notebook.py pcd_colab_kaggle.ipynb` writes a self-contained notebook (repo
embedded as a git bundle) that downloads ImageNet-100 (`tools/prepare_hf_imagenet100.py`), the teacher, calibrates
the PCD-DN threshold (`tools/calibrate_fn.py`), and trains with fp16 AMP, a session time budget and auto-resume.

## Reproduction notes (changes vs. the released code)
* **MHSA was missing.** The released student is `Sequential(backbone, projection_head)`; the MHSA module of
  Sec. 3.2 / Tab. 4 never made it into the repo. `pcd/mhsa.py` implements it as specified: appended after the
  projection head, no position encoding, 8 heads x 64 dims, one token per pixel, concatenated heads projected by a
  1x1 conv back to 256-d, output used for the loss, discarded for fine-tuning. Ablate with `--no-mhsa`.
* **View pairing.** Paper Eq. 3 pairs student and teacher pixels of the *same* image; the released code paired
  student view 1 with teacher view 2 (different crops, so grid index i is not the same location). Default is now
  `--pair-mode same`; `--pair-mode cross` keeps the released behaviour.
* **Teacher kept in eval mode** (it was switched to train mode by `model.train()`, so its BN layers used batch
  statistics, breaking the SpatialAdaptor's distribution-preserving property).
* Crash fixes / training-schedule fixes: the training loop unpacked `ImageFolder`'s `([view1, view2], label)` as
  the two views (crash; otherwise the label would be fed as view 2); LARS `weight_decay=None` crash on the first step; lr scaled with the
  per-GPU batch and integer division (lr = 0 for per-GPU batch < 256); warmup stepped per epoch (lr = 0 during
  epoch 0); `accuracy()` `.view` on a non-contiguous tensor; `torch.load` on torch >= 2.6; checkpoints written
  outside `--output-dir`. MoCo v3 teacher URL: `r-50-1000ep/r-50-1000ep.pth.tar`.

## PCD-DN: dense, spatially-aware negatives (project novelty)
Three switchable changes to the negative set (vanilla PCD when all are off):
1. `--queue-mode pixel|both [--queue-pixels P]`: enqueue P sampled teacher *pixel* features per image (instead of /
   alongside the pooled vector), so negatives come from the same distribution as the positives.
2. `--intra-neg [--intra-radius r]`: other teacher pixels of the same map as negatives, excluding the
   Chebyshev-r neighbourhood of the positive. Forces within-image discrimination.
3. `--fn-threshold d`: drop any negative whose teacher-space cosine similarity to t_i exceeds d (false negatives,
   worse on ImageNet-100 where ~1% of the queue shares the image's class). `d > 1` logs `tq_sim_p99` / `tt_sim_mean`
   without filtering, for calibration.

4. `--fn-scope both|queue|intra`: which negatives the filter applies to (default both). A threshold at the queue
   p99 removes ~1% of queue negatives but ~43% of far intra-image negatives on ImageNet-100.

Presets (paper reproduction, PCD-DN, leave-one-out and single-component ablations) are defined once in
`scripts/presets.txt`. Run directories are named `<preset>_e<epochs>_s<seed>`; `tools/summarize_runs.py` reports
the final-epoch linear-probe top-1 as mean +- std over seeds.

Ablation grid on one machine: `DATA=... bash scripts/run_pcd_dn_ablation.sh [presets...]`.

## PCD-SP: teacher-graded soft positives (project novelty 3)
`--soft-pos [--soft-temp T]` replaces the hand-set radius and the false-negative threshold *inside* the image with a
signal the teacher already provides. Every other pixel j of the teacher map gets a target weight
`q_j ~ exp((t_i.t_j - 1)/T)` (the positive has weight 1, queue negatives 0, all renormalised) and the loss is the
cross-entropy between that target and the student's softmax over {positive, queue, intra pixels}. Same-object pixels
are pulled together in proportion to teacher similarity instead of being masked or pushed away; dissimilar pixels
act as hard negatives; `T -> 0` recovers hard InfoNCE with all other pixels as negatives. It makes the student's
pixel-affinity structure match the teacher's (relational, as in SEED/ReSSL, but pixel-level and inside the image).
Logged: `soft_pos_mass` = target mass left on the exact positive (1 = vanilla, 1/HW = uniform). The loss value is a
cross-entropy against a soft target, so it is not comparable to the hard-label loss of other presets.
Presets: `dn_softpos`, `dn_softpos_pixq`, `dn_softpos_fnq`. Tests: `python tests/test_pcd_dn.py`.

## Cross-attention distillation (project novelty 2)
`--xattn` appends `pcd/cross_attn.py:CrossAttn2d` after the MHSA: queries = student tokens, keys/values = the
teacher's raw backbone map (`--xattn-kv backbone`, 2048-d, L2-normalised, detached) while the loss target stays the
SpatialAdaptor output t. Residual, zero-initialised output projection (the block starts as an identity, so
`pcd_xattn` starts from exactly vanilla PCD), discarded for fine-tuning like the MHSA (only `student.0` is exported).
Because t is a fixed 2-layer function of the raw map, a learned value projection can still partly reproduce t: that
shortcut is what the diagnostics measure. Presets: `pcd_nomhsa` (no attention), `pcd` (self-attention only),
`pcd_xattn` (self + cross), plus `pcd_xattn_leak` (k/v = t, shortcut positive control), `pcd_xattn_drop`
(scheduled-sampling style: 50% of samples skip the block), `pcd_xattn_nomhsa` (cross replaces self). The training
log shows `xattn_ratio` = ||cross-attention branch|| / ||input||.
* `tools/cka_analysis.py`: linear CKA (streamed, float64) of every student stage (backbone / head / mhsa / xattn)
  against the teacher's raw map and t, pixel- and image-level, on held-out val images, with an untrained-student
  floor and error bars over disjoint image chunks. Headline: CKA(backbone, teacher) across variants, and
  final - backbone (alignment that lives only in discarded modules). Pixel-level values of attention stages are only
  meaningful for trained models (an untrained MHSA attends uniformly, making all pixels of an image identical).
* `tools/xattn_control.py`: freeze a trained student, attach a fresh block, train only it, and report held-out loss
  vs steps next to the identity (no block) and the run's own trained block; run it on `pcd_xattn` and on `pcd`.
* `scripts/run_analyses.sh` runs both on whatever has finished; the chained Slurm job calls it after every run.

**Slurm cluster** (1 GPU / 40 CPUs / 24 h per job; never compute on the login node):
```
mkdir -p slurm_logs
sbatch scripts/slurm_all.sbatch          # ONE job: setup + all presets in sequence, resubmits itself (1 job/user QOS)
sbatch scripts/slurm_all.sbatch pcd pcd_nomhsa pcd_xattn               # or an explicit preset list
squeue -u $USER ; python tools/summarize_runs.py runs
```

Reproduction fixes in this branch on top of the list above: teacher loading fails loudly if any MoCo v3 weight
is missing (it used `strict=False` silently); `--seed` now seeds the spawned DDP workers (the released code
seeded only the parent process); defaults follow the paper (100 epochs, 10 warm-up, augmented linear probe).

## Distillation
For single node distributed training:
```
python main_pcd.py {dataset_dir} --rank 0 --world-size 1 -md \
  --student-arch resnet18 --teacher-arch mocov3_r50 \
  --teacher-ckpt {checkpoint_path_of_teacher_model} --output-dir {output_dir}
```

For multi nodes distributed training:
```
# For main node
python main_pcd.py {dataset_dir} --rank 0 --world-size {number_of_nodes} -md \
  --student-arch resnet18 --teacher-arch mocov3_r50 \
  --teacher-ckpt {checkpoint_path_of_teacher_model} --output-dir {output_dir}

# For other nodes
python main_pcd.py {dataset_dir} --rank {index_of_current_node} --world-size {number_of_nodes} -md \
  --dist-url {ip_of_main_node} --student-arch resnet18 --teacher-arch mocov3_r50 \
  --teacher-ckpt {checkpoint_path_of_teacher_model} --output-dir {output_dir}
```

## Models

All models are taken from the original paper ([PCD, ICCV 2023](https://arxiv.org/abs/2211.00218)); nothing here is a
new architecture. The project novelties (dense negatives, region-level contrast, cross-attention) only change the loss
or add a block that is discarded after distillation.

**Teachers** (frozen, self-supervised, `--teacher-arch`): `mocov3_r50` (default; MoCo v3 ResNet-50, 1000 epochs,
`https://dl.fbaipublicfiles.com/moco-v3/r-50-1000ep/r-50-1000ep.pth.tar`), `mocov3_vit`, `byol_r50`, `swav_r50`,
`barlow_twins_r50`.

**Students** (`--student-arch`): `resnet18` (used for all results here), `resnet34`, `mobilenetv3_large`. Only the
backbone is kept for fine-tuning / linear probing; the projection head, MHSA and cross-attention block are discarded.

**Trained backbones** (ResNet-18, MoCo v3 R50 teacher, ImageNet-100, cached center-crop linear probe, final-epoch
top-1) are stored under `results/`, as `r18_backbone.pth` and `r18_backbone_d2.pkl` (detectron2 format):

| Run | Folder | Top-1 (%) |
|---|---|---|
| PCD base model | `results/pcd_base_model` | 75.98 |
| PCD-DN (dense negatives) | `results/dense_negatives_dn` | 75.76 |
| Cross-attention (30 ep) | `results/cross_attention_cka` | 76.12 |
| A2: pooled queue + FN filter (50 ep) | `results/ablations/A2_pooled_queue_fn_filter` | 76.50 |
| A3 | `results/ablations/A3_pooled_queue_intra_neg` | 76.96 |
| A4 | `results/ablations/A4_ablation` | 75.94 |
| PCD / PCD-region / PCD-region k=1 (20 ep) | `results/region_level_pcd/runs/` | 65.72 / 65.46 / 62.44 |

The runs use different schedules (epochs, batch size) and platforms, so the rows are not a controlled comparison; the
20-epoch region runs in particular are short-schedule results.

## Hardware
Trained and tested on three platforms:
* **Google Colab**: 1x NVIDIA T4 (16 GB), 2 CPUs.
* **Kaggle**: 2x NVIDIA T4 (16 GB each), 4 CPUs.
* **Slurm cluster**: 1x NVIDIA RTX 6000 Ada, up to 40 CPUs, 24 h per job.

Batch size is 128 per 16 GB GPU on Colab/Kaggle and 256 global on the cluster, with fp16/bf16 AMP. See the top-level
`README.md` for setup and run commands for each platform.
