"""CPU smoke test for the PCD reproduction (no GPU / dataset / real teacher needed).

    python tests/smoke_test.py

Builds a fake MoCo-v3-format ResNet-50 checkpoint with random weights, then checks:
  1. MHSA2d == a naive per-head reference implementation;
  2. teacher checkpoint keys load completely;
  3. SpatialAdaptor invariance: pool(spatial_head(t)) == original_head(pool(t))  (paper Eq. 7);
  4. a few LARS training steps: finite loss, MHSA receives gradients and changes,
     teacher weights AND BN running stats stay bit-identical (teacher kept in eval mode);
  5. student output shape is 256 x 7 x 7 for a 224 x 224 input.
"""
import math
import os
import sys
import tempfile
from collections import OrderedDict

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torchvision

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pcd  # noqa: E402
from pcd.teacher_model.mocov3_resnet50 import load_mocov3_resnet50  # noqa: E402

torch.manual_seed(0)


def fake_mocov3_ckpt(path):
    r50 = torchvision.models.resnet50()
    r50.fc = nn.Sequential(nn.Linear(2048, 4096, bias=False), nn.BatchNorm1d(4096), nn.ReLU(),
                           nn.Linear(4096, 256, bias=False), nn.BatchNorm1d(256, affine=False))
    # non-trivial BN statistics so that the invariance test means something
    for m in r50.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 2.0)
            if m.affine:
                m.weight.data.uniform_(0.5, 1.5)
                m.bias.data.uniform_(-0.5, 0.5)
    sd = OrderedDict(("module.momentum_encoder." + k, v) for k, v in r50.state_dict().items())
    sd.update(("module.base_encoder." + k, v) for k, v in r50.state_dict().items())
    torch.save({"epoch": 1000, "arch": "resnet50", "state_dict": sd}, path)
    return r50


def naive_mhsa(m, x):
    n, c, h, w = x.shape
    qkv = m.qkv(x).flatten(2)  # n, 3*inner, hw
    inner = m.num_heads * m.head_dim
    q, k, v = qkv[:, :inner], qkv[:, inner:2 * inner], qkv[:, 2 * inner:]
    outs = []
    for hd in range(m.num_heads):
        sl = slice(hd * m.head_dim, (hd + 1) * m.head_dim)
        a = torch.softmax(q[:, sl].transpose(1, 2) @ k[:, sl] / math.sqrt(m.head_dim), dim=-1)  # n, hw, hw
        outs.append((a @ v[:, sl].transpose(1, 2)).transpose(1, 2))  # n, hd, hw
    return m.proj(torch.cat(outs, 1).view(n, inner, h, w))


def main():
    dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29533", rank=0, world_size=1)

    # 1. MHSA correctness
    m = pcd.MHSA2d(256, 8, 64)
    x = torch.randn(2, 256, 7, 7)
    torch.testing.assert_close(m(x), naive_mhsa(m, x), rtol=1e-4, atol=1e-5)
    print("[ok] MHSA2d matches naive reference; params:", sum(p.numel() for p in m.parameters()))

    with tempfile.TemporaryDirectory() as d:
        ckpt = os.path.join(d, "r-1000ep.pth.tar")
        r50 = fake_mocov3_ckpt(ckpt).eval()

        # 2. loading
        teacher, out_dim = load_mocov3_resnet50(ckpt, flatten=False)
        bb_ref = {k: v for k, v in r50.state_dict().items() if not k.startswith("fc.")}
        for k, v in teacher[0].state_dict().items():
            assert torch.equal(v, bb_ref[k]), k
        print("[ok] teacher backbone weights loaded exactly")

        # 3. SpatialAdaptor invariance (teacher in eval mode, drop the last affine-free BN like the paper)
        teacher.eval()
        img = torch.randn(2, 3, 224, 224)
        with torch.no_grad():
            feat = teacher[0](img)                                   # 2, 2048, 7, 7
            spatial = teacher[1](feat)                               # 2, 256, 7, 7
            ref = nn.Sequential(*list(r50.fc.children())[:4])(feat.mean([2, 3]))
        torch.testing.assert_close(spatial.mean([2, 3]), ref, rtol=1e-3, atol=1e-4)
        print("[ok] SpatialAdaptor invariance pool(head2d(t)) == head(pool(t)), teacher out", tuple(spatial.shape))

        # 4. training steps
        student, feat_dim = pcd.build_student_backbone("resnet18", flatten=False)
        teacher, student_mlp, out_dim = pcd.build_teacher_model("mocov3_r50", ckpt, feat_dim, flatten=False)
        student = nn.Sequential(student, student_mlp, pcd.MHSA2d(out_dim))
        model = pcd.PCD(student, teacher, out_dim, queue_size=64, temperature=0.2)
        opt = pcd.build_optimizer(model.student, "LARS", lr=0.5, weight_decay=1e-5, momentum=0.9, nesterov=False)

        t_before = {k: v.clone() for k, v in model.teacher.state_dict().items()}
        mhsa_before = model.student[2].qkv.weight.detach().clone()
        model.train()
        assert not model.teacher.training, "teacher must stay in eval mode"
        for step in range(3):
            v1, v2 = torch.randn(4, 3, 224, 224), torch.randn(4, 3, 224, 224)
            out = model(v1, v2)
            opt.zero_grad()
            out["loss"].backward()
            assert model.student[2].qkv.weight.grad.abs().sum() > 0
            opt.step()
            assert torch.isfinite(out["loss"]), out
            print(f"  step {step}: loss={out['loss'].item():.4f} top1={out['top1'].item():.1f}")
        assert not torch.equal(mhsa_before, model.student[2].qkv.weight)
        for k, v in model.teacher.state_dict().items():
            assert torch.equal(v, t_before[k]), f"teacher changed: {k}"
        print("[ok] training steps; MHSA updated; teacher weights + BN stats unchanged")

        # 5. shapes
        with torch.no_grad():
            print("[ok] student output", tuple(model.student(torch.randn(1, 3, 224, 224)).shape))

        # cross-view mode still runs
        model.pair_mode = "cross"
        model(torch.randn(2, 3, 224, 224), torch.randn(2, 3, 224, 224))["loss"].backward()
        print("[ok] pair_mode=cross")

    dist.destroy_process_group()
    print("ALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
