#!/usr/bin/env python
"""Extract the student backbone from a PCD checkpoint (projection head + MHSA are dropped).

    python tools/export_backbone.py out/checkpoint_0099.pth.tar out/r18_pcd.pth
    python tools/export_backbone.py out/checkpoint_0099.pth.tar out/r18_pcd.pkl --d2 --scale 0.25

--d2     : write a Detectron2 .pkl (same renaming as detectron2/tools/convert-torchvision-to-d2.py)
--scale  : NormRescale constant (paper Sec. 4.1 multiplies LARS-trained conv weights by 0.25 for C4/FCN fine-tuning)
"""
import argparse
import pickle

import torch

p = argparse.ArgumentParser()
p.add_argument("ckpt")
p.add_argument("out")
p.add_argument("--d2", action="store_true")
p.add_argument("--scale", type=float, default=1.0)
args = p.parse_args()

sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)["state_dict"]
prefix = next(pf for pf in ("module.student.0.", "student.0.") if any(k.startswith(pf) for k in sd))
bb = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
if args.scale != 1.0:
    bb = {k: (v * args.scale if v.ndim == 4 else v) for k, v in bb.items()}
print(f"extracted {len(bb)} tensors from '{prefix}*'")

if not args.d2:
    torch.save(bb, args.out)
else:
    newmodel = {}
    for k in list(bb.keys()):
        old_k = k
        if "layer" not in k:
            k = "stem." + k
        for t in [1, 2, 3, 4]:
            k = k.replace(f"layer{t}", f"res{t + 1}")
        for t in [1, 2, 3]:
            k = k.replace(f"bn{t}", f"conv{t}.norm")
        k = k.replace("downsample.0", "shortcut")
        k = k.replace("downsample.1", "shortcut.norm")
        newmodel[k] = bb[old_k].numpy()
    with open(args.out, "wb") as f:
        pickle.dump({"model": newmodel, "__author__": "PCD", "matching_heuristics": True}, f)
print("saved", args.out)
