#!/usr/bin/env python
"""Calibrate the PCD-DN false-negative threshold (--fn-threshold) from the frozen teacher alone.

    python tools/calibrate_fn.py /data/imagenet100 --teacher-ckpt ckpt/r-50-1000ep.pth.tar

The filter compares a positive's teacher feature t_i with candidate negatives in *teacher* space, so its statistics
do not depend on the student: one teacher-only pass over a few thousand images is enough. Prints quantiles of
cos(t_i, n) for pooled-queue, pixel-queue and intra-image (outside the radius) candidates, plus the fraction of
candidates each threshold would remove.
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F
import torchvision.datasets as datasets

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pcd  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("--teacher-arch", default="mocov3_r50")
    p.add_argument("--teacher-ckpt", default="ckpt/r-50-1000ep.pth.tar")
    p.add_argument("--images", type=int, default=8192)
    p.add_argument("--queue-pixels", type=int, default=4)
    p.add_argument("--intra-radius", type=int, default=1)
    p.add_argument("-b", "--batch-size", type=int, default=256)
    p.add_argument("-j", "--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", default=None, help="optional json output path")
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher, _, _ = pcd.build_teacher_model(args.teacher_arch, args.teacher_ckpt, 512, flatten=False)
    teacher = teacher.to(dev).eval()
    ds = datasets.ImageFolder(os.path.join(args.data, "train"), pcd.byol_transform()[0])
    g = torch.Generator().manual_seed(0)
    sub = torch.utils.data.Subset(ds, torch.randperm(len(ds), generator=g)[:args.images].tolist())
    dl = torch.utils.data.DataLoader(sub, args.batch_size, num_workers=args.workers, pin_memory=True)

    feats = []
    with torch.no_grad(), torch.autocast(dev.type, enabled=dev.type == "cuda"):
        for x, _ in dl:
            feats.append(F.normalize(teacher(x.to(dev, non_blocking=True)).float().flatten(2), dim=1).cpu())
    t = torch.cat(feats)                                   # M, C, HW
    M, C, HW = t.shape
    H = W = int(HW ** 0.5)
    half = M // 2
    bank_imgs, query_imgs = t[:half], t[half:]             # negatives and queries come from different images

    pooled_bank = F.normalize(bank_imgs.mean(2), dim=1)    # half, C
    idx = torch.rand(half, HW, generator=g).argsort(1)[:, :args.queue_pixels]
    pixel_bank = torch.gather(bank_imgs, 2, idx[:, None].expand(-1, C, -1)).transpose(1, 2).reshape(-1, C)

    q = query_imgs[:512].transpose(1, 2).reshape(-1, C).to(dev)       # query pixels
    sims = {
        "pooled_queue": (q @ pooled_bank.to(dev).T).flatten(),
        "pixel_queue": (q @ pixel_bank.to(dev).T).flatten(),
    }
    ys, xs = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    ys, xs = ys.flatten(), xs.flatten()
    far = torch.maximum((ys[:, None] - ys).abs(), (xs[:, None] - xs).abs()) > args.intra_radius
    tt = torch.einsum("nci,ncj->nij", query_imgs, query_imgs)          # n, HW, HW
    sims["intra_far"] = tt[:, far].flatten().to(dev)

    qs = torch.tensor([0.5, 0.9, 0.99, 0.999], device=dev)
    res = {}
    print(f"{M} images, feature map {H}x{W}, intra radius {args.intra_radius}")
    print(f"{'candidates':14s} {'p50':>7s} {'p90':>7s} {'p99':>7s} {'p99.9':>7s}   frac removed at d = 0.5 / 0.6 / 0.7 / 0.8 / 0.9")
    for k, v in sims.items():
        v = v[torch.randint(len(v), (min(len(v), 4_000_000),), device=dev)].float()
        quant = torch.quantile(v, qs).tolist()
        frac = [(v > d).float().mean().item() for d in (0.5, 0.6, 0.7, 0.8, 0.9)]
        res[k] = {"quantiles": dict(zip(["p50", "p90", "p99", "p99.9"], quant)), "frac_removed": frac}
        print(f"{k:14s} " + " ".join(f"{x:7.3f}" for x in quant) + "   " + " / ".join(f"{f:.4f}" for f in frac))
    print("Suggested: pick d near the pixel_queue p99-p99.9 (removes ~0.1-1% of queue negatives); check how much of "
          "intra_far it removes -- removing most intra negatives defeats --intra-neg.")
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
