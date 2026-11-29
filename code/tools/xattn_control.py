#!/usr/bin/env python
"""Fresh-cross-attention control for the cross-attention study (proposal Step 5).

    python tools/xattn_control.py /data/imagenet100 runs/pcd_xattn_e100_s0 --teacher-ckpt ckpt/r-50-1000ep.pth.tar \
        --out runs/pcd_xattn_e100_s0/xattn_control.json
    python tools/xattn_control.py /data/imagenet100 runs/pcd_e100_s0 ...   # same control on a vanilla-PCD backbone

Freezes the trained student (backbone, projection head, MHSA; BN in eval mode), attaches a FRESHLY initialised
cross-attention block (same config/init as the run's, or kv=backbone if the run had none) and trains only that block
with the PCD loss against the frozen queue of the checkpoint (no enqueue, so losses are comparable over time).
Held-out loss (ImageNet-100 val, center crop, fixed subset) is reported over training steps, next to
    identity : the frozen student without any cross-attention (the deployed backbone + discarded head)
    trained  : the run's own trained cross-attention block (if the run had one)
Reading: if a fresh block on the cross-attention-trained backbone quickly reaches the trained block's loss, the
alignment is a property of the backbone + attention-to-teacher access rather than of parked weights; compare with
the same control on the vanilla PCD backbone to see how much is just "access to the teacher".
The contrastive loss here is vanilla PCD (pooled-queue negatives, no PCD-DN options), whatever the run used.
"""
import argparse
import json
import os
import sys
import time

import torch
import torchvision.datasets as datasets
import torchvision.transforms as T

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pcd  # noqa: E402
from pcd.cross_attn import CrossAttn2d  # noqa: E402
from pcd.pcd import run_student  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cka_analysis import find_ckpt  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("run", help="run directory or checkpoint")
    p.add_argument("--teacher-ckpt", default="ckpt/r-50-1000ep.pth.tar")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("-b", "--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3, help="AdamW lr for the fresh block")
    p.add_argument("--eval-images", type=int, default=2000)
    p.add_argument("-j", "--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dict(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda")

    path = find_ckpt(args.run)
    _, sd, cfg = pcd.load_checkpoint(path)
    student, teacher, output_dim = pcd.build_student_and_teacher(cfg, args.teacher_ckpt)
    student.load_state_dict({k[len("student."):]: v for k, v in sd.items() if k.startswith("student.")}, strict=True)
    queue = sd["queue"].to(dev)
    tau = float(sd["temperature"])
    model = pcd.PCD(student, teacher, output_dim, queue.shape[1], tau).to(dev)  # vanilla loss, for its loss fn
    model.queue.copy_(queue)
    model.eval()
    for q in model.parameters():
        q.requires_grad = False

    mods = list(student)
    trained_x = mods[-1] if isinstance(mods[-1], CrossAttn2d) else None
    frozen = torch.nn.Sequential(*(mods[:-1] if trained_x is not None else mods))
    xcfg = {**pcd.DEFAULT_CFG, **cfg}
    kv_dim = pcd.model_builder.teacher_backbone_dim(teacher) if xcfg["xattn_kv"] == "backbone" else output_dim
    fresh = CrossAttn2d(output_dim, kv_dim, xcfg["xattn_heads"], xcfg["xattn_head_dim"], drop=0.0,
                        zero_init=xcfg["xattn_zero_init"], kv_source=xcfg["xattn_kv"]).to(dev)
    opt = torch.optim.AdamW(fresh.parameters(), lr=args.lr, weight_decay=0.0)

    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    val = datasets.ImageFolder(os.path.join(args.data, "val"),
                               T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), norm]))
    g = torch.Generator().manual_seed(0)
    val = torch.utils.data.Subset(val, torch.randperm(len(val), generator=g)[:args.eval_images].tolist())
    val_dl = torch.utils.data.DataLoader(val, 100, num_workers=args.workers, pin_memory=True)
    train = datasets.ImageFolder(os.path.join(args.data, "train"), pcd.byol_transform()[0])
    train_dl = torch.utils.data.DataLoader(train, args.batch_size, shuffle=True, num_workers=args.workers,
                                           pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    if len(train_dl) == 0:
        raise SystemExit(f"train set ({len(train)} images) is smaller than one batch ({args.batch_size}); lower -b")

    def loss_of(x, block):
        raw, t = model.teacher_features(x)
        s = run_student(frozen, x, raw, t)[-1]
        if block is not None:
            kv = raw if block.kv_source == "backbone" else t
            s = block(s, kv)
        return model._pixelwise_contrastive_loss(s.float(), t.float())[0]

    @torch.no_grad()
    def evaluate(block):
        if block is not None:
            block.eval()
        tot, n = 0.0, 0
        for x, _ in val_dl:
            x = x.to(dev, non_blocking=True)
            with torch.autocast(**amp):
                tot += float(loss_of(x, block)) * x.shape[0]
            n += x.shape[0]
        return tot / n

    ref = {"identity": evaluate(None)}
    if trained_x is not None:
        ref["trained"] = evaluate(trained_x.to(dev))
    print(f"{os.path.basename(os.path.normpath(args.run))}: held-out loss  identity {ref['identity']:.4f}"
          + (f"  trained-xattn {ref['trained']:.4f}" if "trained" in ref else "  (run has no cross-attention)"))

    curve = [{"step": 0, "loss": evaluate(fresh)}]
    print(f"  fresh step     0: {curve[-1]['loss']:.4f}")
    step, t0 = 0, time.time()
    while step < args.steps:
        for x, _ in train_dl:
            fresh.train()
            x = x.to(dev, non_blocking=True)
            with torch.autocast(**amp):
                loss = loss_of(x, fresh)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if step % args.eval_every == 0 or step == args.steps:
                curve.append({"step": step, "loss": evaluate(fresh), "train_loss": float(loss)})
                print(f"  fresh step {step:5d}: {curve[-1]['loss']:.4f}  (train {float(loss):.4f}, "
                      f"{time.time() - t0:.0f}s)")
            if step >= args.steps:
                break

    res = {"run": args.run, "checkpoint": path, "cfg": cfg, "reference": ref, "fresh_curve": curve,
           "steps": args.steps, "lr": args.lr, "batch_size": args.batch_size, "eval_images": len(val)}
    if "trained" in ref:
        hit = next((c["step"] for c in curve if c["loss"] <= ref["trained"]), None)
        res["steps_to_match_trained"] = hit
        print(f"  fresh block reaches the trained block's loss after: {hit if hit is not None else 'not reached'}")
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)
        print("saved", args.out)


if __name__ == "__main__":
    main()
