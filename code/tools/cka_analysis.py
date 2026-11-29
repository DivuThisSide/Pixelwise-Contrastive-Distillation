#!/usr/bin/env python
"""Linear-CKA diagnostic for the cross-attention study (does the BACKBONE get more teacher-like, or only the
discarded attention modules?).

    python tools/cka_analysis.py /data/imagenet100 runs/pcd_e100_s0 runs/pcd_nomhsa_e100_s0 runs/pcd_xattn_e100_s0 \
        --teacher-ckpt ckpt/r-50-1000ep.pth.tar --out runs/cka.json

For every run (a run directory or a checkpoint file) and every student stage -- backbone (kept for fine-tuning),
head, mhsa, xattn (all discarded) -- linear CKA is computed against two teacher maps:
    T_raw : the teacher's raw backbone feature map (2048-d)      ("teacher's backbone features" in the proposal)
    T_t   : the SpatialAdaptor-projected map t = the loss target (256-d)
on held-out images (ImageNet-100 val, never used for training), center crop 224, at two granularities:
    pixel : every spatial position of every image is a sample (what PCD distils)
    image : globally average-pooled features, one sample per image
Headline: CKA(backbone, T) across variants, and the gap CKA(final stage, T_t) - CKA(backbone, T_t) (how much of the
alignment lives only in modules that are thrown away). Error bars = std over --chunks disjoint image subsets.
An untrained student (--no-random to skip) gives the floor.

linear CKA(X, Y) = ||Xc^T Yc||_F^2 / (||Xc^T Xc||_F ||Yc^T Yc||_F) (Kornblith et al. 2019), Xc = column-centred X.
Computed from streamed sufficient statistics (sums and cross-products in float64), so no feature matrix is stored.
"""
import argparse
import glob
import json
import os
import sys

import torch
import torchvision.datasets as datasets
import torchvision.transforms as T

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pcd  # noqa: E402
from pcd.pcd import run_student, stage_names  # noqa: E402


class CKAStats:
    """Streaming sufficient statistics for linear CKA between pairs of feature streams."""

    def __init__(self):
        self.n, self.s, self.gram, self.cross = 0, {}, {}, {}

    def add(self, feats, pairs):
        """feats: name -> (n, d) float64 tensor (same n rows); pairs: list of (x_name, y_name)."""
        n = next(iter(feats.values())).shape[0]
        self.n += n
        for k, f in feats.items():
            self.s[k] = self.s.get(k, 0) + f.sum(0)
            self.gram[k] = self.gram.get(k, 0) + f.T @ f
        for a, b in pairs:
            self.cross[(a, b)] = self.cross.get((a, b), 0) + feats[a].T @ feats[b]

    def __iadd__(self, o):
        self.n += o.n
        for d_self, d_o in ((self.s, o.s), (self.gram, o.gram), (self.cross, o.cross)):
            for k, v in d_o.items():
                d_self[k] = d_self.get(k, 0) + v
        return self

    def cka(self, a, b):
        n = self.n
        ma, mb = self.s[a] / n, self.s[b] / n
        cab = self.cross[(a, b)] - n * torch.outer(ma, mb)
        caa = self.gram[a] - n * torch.outer(ma, ma)
        cbb = self.gram[b] - n * torch.outer(mb, mb)
        return float((cab ** 2).sum() / (caa.norm() * cbb.norm()))


def linear_cka(x, y):
    """Direct (non-streaming) linear CKA, used by the tests as a reference."""
    x = x - x.mean(0, keepdim=True)
    y = y - y.mean(0, keepdim=True)
    return float((x.T @ y).norm() ** 2 / ((x.T @ x).norm() * (y.T @ y).norm()))


def find_ckpt(path):
    if os.path.isfile(path):
        return path
    numbered = sorted(glob.glob(os.path.join(path, "checkpoint_0*.pth.tar")))
    if numbered:
        return numbered[-1]
    last = os.path.join(path, "checkpoint_last.pth.tar")
    if os.path.isfile(last):
        return last
    raise FileNotFoundError(f"no checkpoint in {path}")


def load_student(path, teacher_ckpt):
    ckpt, sd, cfg = pcd.load_checkpoint(path)
    student, _, _ = pcd.build_student_and_teacher(cfg, teacher_ckpt)
    student.load_state_dict({k[len("student."):]: v for k, v in sd.items() if k.startswith("student.")}, strict=True)
    return student, cfg, ckpt.get("epoch")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", help="ImageFolder root; images are taken from <data>/val (held out)")
    p.add_argument("runs", nargs="+", help="run directories or checkpoint files")
    p.add_argument("--teacher-ckpt", default="ckpt/r-50-1000ep.pth.tar")
    p.add_argument("--teacher-arch", default="mocov3_r50")
    p.add_argument("--images", type=int, default=5000)
    p.add_argument("--chunks", type=int, default=5, help="disjoint image subsets for error bars")
    p.add_argument("-b", "--batch-size", type=int, default=100)
    p.add_argument("-j", "--workers", type=int, default=8)
    p.add_argument("--no-random", action="store_true", help="skip the untrained-student floor")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, teacher, _ = pcd.build_student_and_teacher({"teacher_arch": args.teacher_arch}, args.teacher_ckpt)
    teacher = teacher.to(dev).eval()
    students = {}
    for r in args.runs:
        path = find_ckpt(r)
        s, cfg, ep = load_student(path, args.teacher_ckpt)
        name = os.path.basename(os.path.normpath(r)) if os.path.isdir(r) else os.path.basename(path)
        students[name] = s.to(dev).eval()
        print(f"{name}: {path} (epoch {ep}) stages {stage_names(s)}")
    if not args.no_random:
        torch.manual_seed(0)
        s, _, _ = pcd.build_student_and_teacher({"teacher_arch": args.teacher_arch}, args.teacher_ckpt)
        students["untrained"] = s.to(dev).eval()

    tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    ds = datasets.ImageFolder(os.path.join(args.data, "val"), tf)
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(len(ds), generator=g)[:args.images].tolist()
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), args.batch_size, num_workers=args.workers,
                                     pin_memory=True)

    names = {k: stage_names(s) for k, s in students.items()}
    stats = {lvl: [CKAStats() for _ in range(args.chunks)] for lvl in ("pixel", "image")}
    seen = 0
    with torch.no_grad():
        for bi, (x, _) in enumerate(dl):
            x = x.to(dev, non_blocking=True)
            raw, t = teacher[0](x), None
            t = teacher[1](raw)
            feats_map = {"T_raw": raw, "T_t": t}
            for k, s in students.items():
                for stage, f in zip(names[k], run_student(s, x, raw, t)):
                    feats_map[f"{k}/{stage}"] = f
            size = t.shape[-2:]
            pairs = [(f"{k}/{st}", tn) for k in students for st in names[k] for tn in ("T_raw", "T_t")]
            for lvl in ("pixel", "image"):
                feats = {}
                for key, f in feats_map.items():
                    f = f.double()
                    if lvl == "pixel":
                        if f.shape[-2:] != size:
                            f = torch.nn.functional.interpolate(f, size=size, mode="bilinear", align_corners=False)
                        feats[key] = f.flatten(2).transpose(1, 2).reshape(-1, f.shape[1])
                    else:
                        feats[key] = f.mean((2, 3))
                stats[lvl][bi % args.chunks].add(feats, pairs)
            seen += x.shape[0]
            if bi % 10 == 0:
                print(f"  {seen}/{len(idx)} images")

    totals = {}
    for lvl in ("pixel", "image"):
        totals[lvl] = CKAStats()
        for c in stats[lvl]:
            totals[lvl] += c
    res = {"images": seen, "chunks": args.chunks, "runs": {}}
    for k in students:
        res["runs"][k] = {}
        for st in names[k]:
            for tn in ("T_raw", "T_t"):
                for lvl in ("pixel", "image"):
                    total = totals[lvl]
                    per = torch.tensor([c.cka(f"{k}/{st}", tn) for c in stats[lvl] if c.n > 0])
                    res["runs"][k][f"{st}|{tn}|{lvl}"] = {
                        "cka": total.cka(f"{k}/{st}", tn), "chunk_mean": float(per.mean()),
                        "chunk_std": float(per.std()) if len(per) > 1 else float("nan")}

    for lvl in ("pixel", "image"):
        print(f"\nlinear CKA vs teacher, {lvl}-level, {seen} held-out images (+- std over {args.chunks} chunks)")
        print(f"{'run':28s} {'backbone~T_raw':>16s} {'backbone~T_t':>16s} {'final~T_t':>16s} {'final-bb (T_t)':>15s}"
              f"  final stage")
        for k in students:
            r = res["runs"][k]
            fin = names[k][-1]
            fmt = lambda e: f"{e['cka']:.3f}+-{e['chunk_std']:.3f}"  # noqa: E731
            gap = r[f"{fin}|T_t|{lvl}"]["cka"] - r[f"backbone|T_t|{lvl}"]["cka"]
            print(f"{k:28s} {fmt(r[f'backbone|T_raw|{lvl}']):>16s} {fmt(r[f'backbone|T_t|{lvl}']):>16s} "
                  f"{fmt(r[f'{fin}|T_t|{lvl}']):>16s} {gap:>+15.3f}  {fin}")
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)
        print("saved", args.out)


if __name__ == "__main__":
    main()
