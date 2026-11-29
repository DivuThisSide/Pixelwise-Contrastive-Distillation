#!/usr/bin/env python
"""Download ImageNet-100 (CMC class split) from Hugging Face and write it as an ImageFolder tree.

Default source `Yunzhe/ImageNet-100`: ungated, exactly the 100 CMC classes (tools/imagenet100.txt), 126,689 train /
5,000 val, original resolution, ~15 GB. (`clane9/imagenet-100` is only 8.4 GB but pre-shrunk to 160 px on the short
side, i.e. smaller than the 224 crops PCD trains on -- avoid it.)

    python tools/prepare_hf_imagenet100.py /content/imagenet100 [--short-side 256] [--workers 4]

Output: {dst}/train/<label:03d>/*.jpg and {dst}/val/<label:03d>/*.jpg (label = index in the source's class list).
Images are re-encoded with the shorter side resized to --short-side (default 256; 0 = keep original) so that
JPEG decoding is cheap on the 2-4 CPU cores of Colab/Kaggle. Resumable: finished shards are skipped.
"""
import argparse
import io
import os
from concurrent.futures import ProcessPoolExecutor

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from PIL import Image

DEFAULT_REPO = "Yunzhe/ImageNet-100"


def convert_shard(job):
    path, out_root, short_side, tag = job
    done = os.path.join(out_root, f".done_{tag}")
    if os.path.exists(done):
        return tag, 0
    table = pq.read_table(path, columns=["image", "label"])
    images, labels = table.column("image").to_pylist(), table.column("label").to_pylist()
    for i, (img, lab) in enumerate(zip(images, labels)):
        d = os.path.join(out_root, f"{lab:03d}")
        os.makedirs(d, exist_ok=True)
        im = Image.open(io.BytesIO(img["bytes"])).convert("RGB")
        if short_side and min(im.size) > short_side:
            w, h = im.size
            r = short_side / min(w, h)
            im = im.resize((max(1, round(w * r)), max(1, round(h * r))), Image.BICUBIC)
        im.save(os.path.join(d, f"{tag}_{i:05d}.jpg"), quality=90)
    open(done, "w").close()
    return tag, len(images)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dst")
    p.add_argument("--short-side", type=int, default=256)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--repo", default=DEFAULT_REPO)
    p.add_argument("--splits", default="train,val", help="parquet file prefixes under data/ (val or validation)")
    p.add_argument("--cache-dir", default=None, help="where HF downloads the parquet shards (~15 GB; can be deleted afterwards)")
    args = p.parse_args()

    splits = args.splits.split(",")
    local = snapshot_download(args.repo, repo_type="dataset", cache_dir=args.cache_dir,
                              allow_patterns=[f"data/{s}-*.parquet" for s in splits])
    jobs = []
    for s in splits:
        out = os.path.join(args.dst, "val" if s in ("val", "validation", "test") else s)
        os.makedirs(out, exist_ok=True)
        shards = sorted(f for f in os.listdir(os.path.join(local, "data")) if f.startswith(s + "-"))
        jobs += [(os.path.join(local, "data", f), out, args.short_side, f.split(".")[0]) for f in shards]
    with ProcessPoolExecutor(args.workers) as ex:
        for tag, n in ex.map(convert_shard, jobs):
            print(f"{tag}: {n} images" if n else f"{tag}: already done", flush=True)
    for s in ("train", "val"):
        root = os.path.join(args.dst, s)
        if os.path.isdir(root):
            n = sum(len(fs) for _, _, fs in os.walk(root)) - sum(f.startswith(".done") for f in os.listdir(root))
            print(f"{s}: {len(os.listdir(root)) - sum(f.startswith('.done') for f in os.listdir(root))} classes, {n} images")


if __name__ == "__main__":
    main()
