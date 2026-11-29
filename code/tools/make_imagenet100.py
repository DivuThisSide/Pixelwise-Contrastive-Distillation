#!/usr/bin/env python
"""Build ImageNet-100 (CMC class split, tools/imagenet100.txt) as a symlink tree.

    python tools/make_imagenet100.py /data/imagenet /data/imagenet100

Expects {src}/train/<wnid>/*.JPEG and {src}/val/<wnid>/*.JPEG (class-folder layout).
Use --frac to further subsample training images per class for quick runs.
"""
import argparse
import os
import random

p = argparse.ArgumentParser()
p.add_argument("src")
p.add_argument("dst")
p.add_argument("--classes", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "imagenet100.txt"))
p.add_argument("--frac", type=float, default=1.0, help="fraction of train images kept per class")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

wnids = [l.strip() for l in open(args.classes) if l.strip()]
rng = random.Random(args.seed)
for split in ("train", "val"):
    n = 0
    for w in wnids:
        s = os.path.join(args.src, split, w)
        if not os.path.isdir(s):
            raise SystemExit(f"missing {s} (val must also be in class-folder layout)")
        d = os.path.join(args.dst, split, w)
        os.makedirs(d, exist_ok=True)
        files = sorted(os.listdir(s))
        if split == "train" and args.frac < 1.0:
            files = rng.sample(files, max(1, int(len(files) * args.frac)))
        for f in files:
            t = os.path.join(d, f)
            if not os.path.exists(t):
                os.symlink(os.path.abspath(os.path.join(s, f)), t)
        n += len(files)
    print(f"{split}: {len(wnids)} classes, {n} images")
