"""Tests for the cross-attention study (CPU, fake teacher, ~1 min).

    python tests/test_xattn.py
"""
import math
import os
import sys
import tempfile

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import pcd  # noqa: E402
from pcd.cross_attn import CrossAttn2d  # noqa: E402
from pcd.pcd import run_student, stage_names  # noqa: E402
from cka_analysis import CKAStats, linear_cka  # noqa: E402
from smoke_test import fake_mocov3_ckpt  # noqa: E402

torch.manual_seed(0)


def naive_xattn(m, x, kv):
    n, c, h, w = x.shape
    kv = F.normalize(F.interpolate(kv, size=(h, w), mode="bilinear", align_corners=False)
                     if kv.shape[-2:] != (h, w) else kv, dim=1)
    q = m.q(x).flatten(2)
    k, v = m.kv(kv).flatten(2).chunk(2, dim=1)
    outs = []
    for hd in range(m.num_heads):
        sl = slice(hd * m.head_dim, (hd + 1) * m.head_dim)
        a = torch.softmax(q[:, sl].transpose(1, 2) @ k[:, sl] / math.sqrt(m.head_dim), -1)
        outs.append((a @ v[:, sl].transpose(1, 2)).transpose(1, 2))
    return x + m.proj(torch.cat(outs, 1).view(n, -1, h, w))


def test_block():
    x, kv = torch.randn(2, 16, 3, 3), torch.randn(2, 40, 5, 5)
    m = CrossAttn2d(16, 40, num_heads=2, head_dim=4, zero_init=True)
    assert torch.equal(m(x, kv), x), "zero-init block must start as an exact identity"
    m = CrossAttn2d(16, 40, num_heads=2, head_dim=4, zero_init=False)
    assert torch.allclose(m(x, kv), naive_xattn(m, x, kv), atol=1e-5)
    assert m.last_ratio > 0
    print("[ok] CrossAttn2d == naive multi-head cross-attention (with k/v resize + L2 norm); zero-init = identity")

    # gradients reach queries and the block, never the teacher map
    x = torch.randn(2, 16, 3, 3, requires_grad=True)
    kv = torch.randn(2, 40, 3, 3, requires_grad=True)
    m(x, kv).sum().backward()
    assert x.grad.abs().sum() > 0 and kv.grad is None and m.kv.weight.grad.abs().sum() > 0
    print("[ok] gradients flow to student tokens and block params; teacher map gets none (detached)")

    # drop: per-sample skipping in training only
    m = CrossAttn2d(16, 40, num_heads=2, head_dim=4, zero_init=False, drop=0.5).train()
    x, kv = torch.randn(64, 16, 3, 3), torch.randn(64, 40, 3, 3)
    torch.manual_seed(1)
    out = m(x, kv)
    same = (out - x).flatten(1).abs().amax(1) == 0
    assert 0 < same.sum() < 64, same.sum()
    m.eval()
    assert not ((m(x, kv) - x).flatten(1).abs().amax(1) == 0).any()
    print(f"[ok] xattn drop=0.5 skipped {int(same.sum())}/64 samples in train mode, none in eval mode")


def test_model(tmp):
    ck = os.path.join(tmp, "fake_mocov3.pth.tar")
    fake_mocov3_ckpt(ck)
    cfg_x = {"xattn": True}
    s_x, teacher, out_dim = pcd.build_student_and_teacher(cfg_x, ck)
    s_p, _, _ = pcd.build_student_and_teacher({}, ck)
    assert stage_names(s_x) == ["backbone", "head", "mhsa", "xattn"] and stage_names(s_p) == ["backbone", "head", "mhsa"]
    assert isinstance(s_x[3], CrossAttn2d) and s_x[3].kv.in_channels == 2048
    s_t, _, _ = pcd.build_student_and_teacher({"xattn": True, "xattn_kv": "target", "mhsa": False}, ck)
    assert stage_names(s_t) == ["backbone", "head", "xattn"] and s_t[2].kv.in_channels == 256
    # backbone keys unchanged by adding the block -> export_backbone / linear probe / detectron2 untouched
    assert {k for k in s_x.state_dict() if k.startswith("0.")} == {k for k in s_p.state_dict() if k.startswith("0.")}
    # LARS covers every parameter of the block
    pcd.build_optimizer(s_x, "LARS", lr=0.1, weight_decay=1e-5, momentum=0.9, nesterov=False)
    print("[ok] builder: stage layout, kv dims (2048 raw / 256 target), backbone keys unchanged, LARS covers all")

    # PCD with cross-attention: zero-init => identical outputs to vanilla PCD at step 0 (same student weights)
    s_p.load_state_dict({k: v for k, v in s_x.state_dict().items() if not k.startswith("3.")})
    m_x = pcd.PCD(s_x, teacher, out_dim, 64, 0.2).train()
    x = torch.randn(2, 3, 64, 64)
    raw, t = m_x.teacher_features(x)
    assert torch.allclose(t, teacher(x), atol=1e-5), "teacher_features must equal teacher(x)"
    s_x.eval(), s_p.eval()
    a = run_student(s_x, x, raw, t)[-1]
    b = run_student(s_p, x, raw, t)[-1]
    assert torch.equal(a, b)
    m_x.train()
    t_before = {k: v.clone() for k, v in teacher.state_dict().items()}
    opt = pcd.build_optimizer(s_x, "LARS", lr=0.5, weight_decay=1e-5, momentum=0.9, nesterov=False)
    for _ in range(3):
        out = m_x(torch.randn(4, 3, 64, 64), torch.randn(4, 3, 64, 64))
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
    assert math.isfinite(out["loss"].item()) and "xattn_ratio" in out
    assert s_x[3].proj.weight.abs().sum() > 0, "zero-initialised projection must start learning"
    assert all(torch.equal(t_before[k], v) for k, v in teacher.state_dict().items()), "teacher must not change"
    print(f"[ok] PCD+xattn: starts identical to PCD, trains (loss {out['loss'].item():.3f}, "
          f"xattn_ratio {float(out['xattn_ratio']):.4f}), teacher untouched")

    # checkpoint round trip with and without stored cfg
    sd = {"module." + k: v for k, v in m_x.state_dict().items()}
    for with_cfg in (True, False):
        path = os.path.join(tmp, f"ck_{with_cfg}.pth.tar")
        torch.save({"epoch": 1, "state_dict": sd, **({"cfg": {**pcd.DEFAULT_CFG, **cfg_x}} if with_cfg else {})}, path)
        _, sd2, cfg2 = pcd.load_checkpoint(path)
        assert cfg2["xattn"] and cfg2["mhsa"]
        s2, _, _ = pcd.build_student_and_teacher(cfg2, ck)
        s2.load_state_dict({k[len("student."):]: v for k, v in sd2.items() if k.startswith("student.")}, strict=True)
    print("[ok] checkpoint -> cfg -> rebuild -> strict load (with stored cfg and with inferred cfg)")


def test_cka():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(500, 12, generator=g, dtype=torch.float64)
    y = x @ torch.randn(12, 7, generator=g, dtype=torch.float64) + 0.5 * torch.randn(500, 7, generator=g,
                                                                                      dtype=torch.float64)
    q, _ = torch.linalg.qr(torch.randn(12, 12, generator=g, dtype=torch.float64))
    assert abs(linear_cka(x, x) - 1) < 1e-10
    assert abs(linear_cka(x @ q * 3.0 + 2.0, y) - linear_cka(x, y)) < 1e-10, "orthogonal/scale/shift invariance"
    chunks = [CKAStats() for _ in range(3)]
    for i, (xa, ya) in enumerate(zip(x.split(64), y.split(64))):
        chunks[i % 3].add({"x": xa, "y": ya}, [("x", "y")])
    total = CKAStats()
    for c in chunks:
        total += c
    assert abs(total.cka("x", "y") - linear_cka(x, y)) < 1e-10
    print(f"[ok] streaming CKA == direct CKA ({linear_cka(x, y):.4f}); CKA(X,X)=1; invariances hold")


if __name__ == "__main__":
    test_block()
    test_cka()
    with tempfile.TemporaryDirectory() as d:
        test_model(d)
    print("ALL CROSS-ATTENTION TESTS PASSED")
