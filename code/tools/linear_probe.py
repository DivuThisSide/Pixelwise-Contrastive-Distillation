#!/usr/bin/env python
"""Linear probing of a frozen PCD student backbone (paper Sec. 4.1 protocol, scaled by flags).

single GPU : python tools/linear_probe.py /data/imagenet100 out/r18_pcd.pth --out-dir out/lin
multi GPU  : torchrun --nproc_per_node 4 tools/linear_probe.py /data/imagenet100 out/r18_pcd.pth

Paper: nesterov SGD, 100 epochs, batch 1024, lr 0.8 (base 0.2 x bs/256), cosine, momentum 0.9, wd 0,
RandomResizedCrop(224)+flip for training, single center crop for eval.

--cached (single GPU): cheap proxy for small compute budgets. Extracts center-crop features of the frozen
backbone once (train + val), then trains the same linear classifier on the cached features in seconds.
Not the paper protocol (no train-time augmentation), but consistent across runs for ablation ranking.
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torchvision.datasets as datasets
import torchvision.transforms as T

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pcd.backbone import resnet  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("data")
p.add_argument("weights", help="backbone state dict from tools/export_backbone.py ('none' = random init)")
p.add_argument("--arch", default="resnet18")
p.add_argument("--epochs", type=int, default=100)
p.add_argument("-b", "--batch-size", type=int, default=1024, help="global batch size")
p.add_argument("--base-lr", type=float, default=0.2)
p.add_argument("-j", "--workers", type=int, default=8)
p.add_argument("--out-dir", default=".")
p.add_argument("--out-name", default="linear_probe.json")
p.add_argument("--cached", action="store_true", help="train on cached center-crop features (fast proxy)")
args = p.parse_args()

distributed = "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1
if distributed:
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
else:
    rank, world = 0, 1
dev = torch.device("cuda")
torch.backends.cudnn.benchmark = True
amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

backbone = getattr(resnet, args.arch)(flatten=False)
if args.weights != "none":
    msg = backbone.load_state_dict(torch.load(args.weights, map_location="cpu"), strict=True)
    if rank == 0:
        print("loaded", args.weights, msg)
backbone = backbone.to(dev).eval()
for q in backbone.parameters():
    q.requires_grad = False
feat_dim = backbone(torch.zeros(1, 3, 224, 224, device=dev)).shape[1]

norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train_ds = datasets.ImageFolder(os.path.join(args.data, "train"),
                                T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip(), T.ToTensor(), norm]))
val_ds = datasets.ImageFolder(os.path.join(args.data, "val"),
                              T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), norm]))
num_classes = len(train_ds.classes)
tr_sampler = torch.utils.data.distributed.DistributedSampler(train_ds) if distributed else None
va_sampler = torch.utils.data.distributed.DistributedSampler(val_ds, shuffle=False) if distributed else None
per_gpu = args.batch_size // world
train_loader = torch.utils.data.DataLoader(train_ds, per_gpu, shuffle=tr_sampler is None, sampler=tr_sampler,
                                           num_workers=args.workers, pin_memory=True, drop_last=True,
                                           persistent_workers=args.workers > 0)
val_loader = torch.utils.data.DataLoader(val_ds, per_gpu, sampler=va_sampler, num_workers=args.workers,
                                         pin_memory=True)

head = nn.Linear(feat_dim, num_classes).to(dev)
head.weight.data.normal_(0, 0.01)
head.bias.data.zero_()
if distributed:
    head = nn.parallel.DistributedDataParallel(head, device_ids=[dev.index or torch.cuda.current_device()])
lr = args.base_lr * args.batch_size / 256
opt = torch.optim.SGD(head.parameters(), lr, momentum=0.9, weight_decay=0., nesterov=True)
crit = nn.CrossEntropyLoss()


def features(x):
    with torch.no_grad(), torch.autocast("cuda", dtype=amp_dtype):
        return backbone(x).float().mean([2, 3])


if args.cached:
    assert not distributed, "--cached runs on a single GPU"
    center = val_ds.transform

    def extract(ds):
        ds.transform = center
        dl = torch.utils.data.DataLoader(ds, 512, num_workers=args.workers, pin_memory=True)
        fs, ys = [], []
        for x, y in dl:
            fs.append(features(x.to(dev, non_blocking=True)))
            ys.append(y.to(dev))
        return torch.cat(fs), torch.cat(ys)

    t0 = time.time()
    ftr, ytr = extract(train_ds)
    fva, yva = extract(val_ds)
    print(f"cached features train {tuple(ftr.shape)} val {tuple(fva.shape)} in {time.time() - t0:.0f}s")
    steps_per_ep = len(ftr) // args.batch_size
    iters = steps_per_ep * args.epochs
    it, log = 0, []
    for ep in range(args.epochs):
        perm = torch.randperm(len(ftr), device=dev)
        for b in range(steps_per_ep):
            idx = perm[b * args.batch_size:(b + 1) * args.batch_size]
            for g in opt.param_groups:
                g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * it / iters))
            loss = crit(head(ftr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            it += 1
        if (ep + 1) % 10 == 0 or ep + 1 == args.epochs:
            with torch.no_grad():
                top5 = head(fva).topk(min(5, num_classes), 1).indices
            top1 = (top5[:, 0] == yva).float().mean().item() * 100
            top5 = (top5 == yva[:, None]).any(1).float().mean().item() * 100
            print(f"ep {ep + 1}: loss {loss.item():.3f} top1 {top1:.2f} top5 {top5:.2f}")
            log.append({"epoch": ep + 1, "top1": top1, "top5": top5})
    os.makedirs(args.out_dir, exist_ok=True)
    res = {"weights": args.weights, "protocol": "cached-center-crop", "final_top1": log[-1]["top1"],
           "best_top1": max(r["top1"] for r in log), "log": log}
    json.dump(res, open(os.path.join(args.out_dir, args.out_name), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "log"}))
    sys.exit(0)


def evaluate():
    correct = torch.zeros(2, device=dev)
    head.eval()
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            top5 = head(features(x)).topk(min(5, num_classes), 1).indices
            correct[0] += (top5[:, 0] == y).sum()
            correct[1] += (top5 == y[:, None]).any(1).sum()
    if distributed:
        dist.all_reduce(correct)
    head.train()
    return (correct * 100 / len(val_ds)).tolist()


iters = len(train_loader) * args.epochs
it, best, log = 0, 0.0, []
for ep in range(args.epochs):
    if tr_sampler:
        tr_sampler.set_epoch(ep)
    t0 = time.time()
    for x, y in train_loader:
        for g in opt.param_groups:
            g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * it / iters))
        x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        loss = crit(head(features(x)), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        it += 1
    if (ep + 1) % 5 == 0 or ep + 1 == args.epochs:
        top1, top5 = evaluate()
        best = max(best, top1)
        if rank == 0:
            print(f"ep {ep + 1}: loss {loss.item():.3f} top1 {top1:.2f} top5 {top5:.2f} ({time.time() - t0:.0f}s/ep)")
            log.append({"epoch": ep + 1, "top1": top1, "top5": top5})
if rank == 0:
    os.makedirs(args.out_dir, exist_ok=True)
    res = {"weights": args.weights, "protocol": "paper-augmented", "final_top1": log[-1]["top1"], "best_top1": best, "log": log}
    json.dump(res, open(os.path.join(args.out_dir, args.out_name), "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "log"}))
