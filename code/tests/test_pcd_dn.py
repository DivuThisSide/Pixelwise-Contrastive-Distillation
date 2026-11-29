"""Correctness tests for PCD-DN (CPU, tiny nets, a few seconds).

    python tests/test_pcd_dn.py
"""
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pcd.pcd import PCD  # noqa: E402

torch.manual_seed(0)
C, K, TAU = 16, 32, 0.2


def tiny(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Conv2d(3, C, 4, 4), nn.BatchNorm2d(C), nn.ReLU(), nn.Conv2d(C, C, 1))


def make(**kw):
    m = PCD(tiny(1), tiny(2), C, K, TAU, **kw)
    m.queue.copy_(F.normalize(torch.randn(C, K), dim=0))
    return m


def reference_loss(m, s_out, t_out):
    """Direct per-pixel loop over L_i^DN = -log exp(s.t/tau) / (exp(s.t/tau) + sum_{n in N_valid} exp(s.n/tau))."""
    N, _, H, W = s_out.shape
    s = F.normalize(s_out.flatten(2), dim=1)
    t = F.normalize(t_out.flatten(2), dim=1)
    total = 0.
    for n in range(N):
        for i in range(H * W):
            yi, xi = divmod(i, W)
            si, ti = s[n, :, i], t[n, :, i]
            def keep(c, scope):
                return m.fn_threshold is None or m.fn_scope not in ("both", scope) or float(ti @ c) <= m.fn_threshold
            cands = [m.queue[:, k] for k in range(K) if keep(m.queue[:, k], "queue")]
            if m.intra_neg:
                for j in range(H * W):
                    yj, xj = divmod(j, W)
                    if max(abs(yi - yj), abs(xi - xj)) > m.intra_radius and keep(t[n, :, j], "intra"):
                        cands.append(t[n, :, j])
            num = math.exp(float(si @ ti) / TAU)
            den = num + sum(math.exp(float(si @ c) / TAU) for c in cands)
            total += -math.log(num / den)
    return total / (N * H * W)


def reference_soft_loss(m, s_out, t_out):
    """Per-pixel loop for PCD-SP: cross-entropy between the teacher-derived target
    {t_i: 1, t_j: exp((t_i.t_j-1)/T)} / Z (queue: 0) and softmax(s_i . [t_i, queue, t_j!=i] / tau)."""
    N, _, H, W = s_out.shape
    s = F.normalize(s_out.flatten(2), dim=1)
    t = F.normalize(t_out.flatten(2), dim=1)
    total = 0.
    for n in range(N):
        for i in range(H * W):
            si, ti = s[n, :, i], t[n, :, i]
            others = [j for j in range(H * W) if j != i]
            cands = [ti] + [m.queue[:, k] for k in range(K)] + [t[n, :, j] for j in others]
            lg = torch.tensor([float(si @ c) / TAU for c in cands], dtype=torch.float64)
            logp = lg - torch.logsumexp(lg, 0)
            w = [1.] + [0.] * K + [math.exp((float(ti @ t[n, :, j]) - 1.) / m.soft_temp) for j in others]
            tgt = torch.tensor(w, dtype=torch.float64)
            total += float(-(tgt / tgt.sum() * logp).sum())
    return total / (N * H * W)


def check_soft(name, **kw):
    m = make(soft_pos=True, **kw)
    s_out, t_out = torch.randn(2, C, 4, 4), torch.randn(2, C, 4, 4)
    loss, stats = m._pixelwise_contrastive_loss(s_out, t_out)
    ref = reference_soft_loss(m, s_out, t_out)
    assert abs(loss.item() - ref) < 1e-4, (name, loss.item(), ref)
    print(f"[ok] {name:38s} loss={loss.item():.5f} ref={ref:.5f} {({k: round(float(v), 3) for k, v in stats.items()})}")


def check(name, **kw):
    m = make(**kw)
    s_out, t_out = torch.randn(2, C, 4, 4), torch.randn(2, C, 4, 4)
    loss, stats = m._pixelwise_contrastive_loss(s_out, t_out)
    ref = reference_loss(m, s_out, t_out)
    assert abs(loss.item() - ref) < 1e-4, (name, loss.item(), ref)
    print(f"[ok] {name:38s} loss={loss.item():.5f} ref={ref:.5f} {({k: round(float(v), 3) for k, v in stats.items()})}")


def main():
    check("vanilla PCD")
    check("intra r=1", intra_neg=True, intra_radius=1)
    check("intra r=0 (only self excluded)", intra_neg=True, intra_radius=0)
    check("fn filter 0.3", fn_threshold=0.3)
    check("intra r=1 + fn 0.2", intra_neg=True, intra_radius=1, fn_threshold=0.2)
    check("intra r=1 + fn 0.2 (queue only)", intra_neg=True, intra_radius=1, fn_threshold=0.2, fn_scope="queue")
    check("intra r=1 + fn 0.2 (intra only)", intra_neg=True, intra_radius=1, fn_threshold=0.2, fn_scope="intra")

    # PCD-SP (soft positives)
    check_soft("soft pos T=0.1", soft_temp=0.1)
    check_soft("soft pos T=0.5", soft_temp=0.5)
    # T -> 0: target becomes one-hot, logits are those of intra-neg with only self excluded (r=0)
    s_out, t_out = torch.randn(2, C, 4, 4), torch.randn(2, C, 4, 4)
    a, _ = make(intra_neg=True, intra_radius=0)._pixelwise_contrastive_loss(s_out, t_out)
    b, st = make(soft_pos=True, soft_temp=1e-4)._pixelwise_contrastive_loss(s_out, t_out)
    assert abs(a.item() - b.item()) < 1e-4 and st["soft_pos_mass"] > 0.999, (a, b, st)
    # T large: neighbours share the target roughly uniformly -> positive keeps only ~1/HW of the mass
    _, st = make(soft_pos=True, soft_temp=1e3)._pixelwise_contrastive_loss(s_out, t_out)
    assert abs(float(st["soft_pos_mass"]) - 1 / 16) < 1e-2, st
    # gradients finite, none reaches the teacher side
    s_g = torch.randn(2, C, 4, 4, requires_grad=True)
    t_g = torch.randn(2, C, 4, 4, requires_grad=True)
    loss, _ = make(soft_pos=True, fn_threshold=0.5, fn_scope="queue")._pixelwise_contrastive_loss(s_g, t_g)
    loss.backward()
    assert torch.isfinite(s_g.grad).all() and s_g.grad.abs().sum() > 0 and (t_g.grad is None or t_g.grad.abs().sum() == 0)
    print("[ok] soft pos: T->0 == intra r=0; T->inf spreads target; gradients finite, teacher detached")

    # PCD-R (region-level contrast)
    s_out, t_out = torch.randn(3, C, 4, 4), torch.randn(3, C, 4, 4)
    m = make(region_weight=1.0, region_k=3)
    regions = F.one_hot(torch.randint(0, 3, (3, 16)), 3)
    regions[1, :, 2] = 0; regions[1, :, 0] = 1                    # image 1: region 2 empty -> must be skipped
    loss, st = m._region_contrastive_loss(s_out, t_out, regions)
    sn, tn = F.normalize(s_out.flatten(2), dim=1), F.normalize(t_out.flatten(2), dim=1)
    rs, rt = [], []
    for n in range(3):
        for r in range(3):
            sel = regions[n, :, r].bool()
            if sel.any():
                rs.append(F.normalize(sn[n][:, sel].sum(1), dim=0)); rt.append(F.normalize(tn[n][:, sel].sum(1), dim=0))
    ref = 0.
    for a in range(len(rs)):
        lg = torch.tensor([float(rs[a] @ b) / TAU for b in rt] + [float(rs[a] @ m.queue[:, k]) / TAU for k in range(K)])
        ref += float(-(lg[a] - torch.logsumexp(lg, 0)))
    ref /= len(rs)
    assert abs(loss.item() - ref) < 1e-4 and abs(float(st["regions_per_img"]) - 8 / 3) < 1e-6, (loss, ref, st)
    # k = 1: region contrast == image-level contrast of mean-pooled features against batch + queue
    l1, _ = make(region_weight=1.0, region_k=1)._region_contrastive_loss(s_out, t_out)
    ps, pt = F.normalize(sn.sum(2), dim=1), F.normalize(tn.sum(2), dim=1)
    lg = torch.cat([ps @ pt.T, ps @ m.queue], 1) / TAU
    assert abs(l1.item() - F.cross_entropy(lg, torch.arange(3)).item()) < 1e-5
    # k-means recovers two clearly separated halves of a teacher map
    a, b = F.normalize(torch.randn(C), dim=0), F.normalize(torch.randn(C), dim=0)
    tmap = torch.stack([a] * 8 + [b] * 8)[None] + 0.01 * torch.randn(1, 16, C)
    asg = make(region_weight=1.0, region_k=2)._teacher_regions(F.normalize(tmap, dim=-1)).argmax(-1)[0]
    assert len(set(asg[:8].tolist())) == 1 and len(set(asg[8:].tolist())) == 1 and asg[0] != asg[8], asg
    # gradients reach the student only
    s_g = torch.randn(2, C, 4, 4, requires_grad=True)
    t_g = torch.randn(2, C, 4, 4, requires_grad=True)
    lr, _ = make(region_weight=1.0)._region_contrastive_loss(s_g, t_g)
    lr.backward()
    assert torch.isfinite(s_g.grad).all() and s_g.grad.abs().sum() > 0 and t_g.grad is None
    try:
        make(region_weight=1.0, pair_mode="cross"); raise AssertionError("cross pairing must be rejected")
    except AssertionError as e:
        assert "same view" in str(e)
    print(f"[ok] region loss == per-region reference ({loss.item():.5f}); k=1 == image-level; k-means splits halves")

    # fn threshold > 1 filters nothing -> identical to vanilla
    s_out, t_out = torch.randn(2, C, 4, 4), torch.randn(2, C, 4, 4)
    a, _ = make()._pixelwise_contrastive_loss(s_out, t_out)
    b, st = make(fn_threshold=1.01)._pixelwise_contrastive_loss(s_out, t_out)
    assert torch.allclose(a, b) and st["fn_q_frac"] == 0
    print("[ok] fn_threshold>1 == vanilla (stats-only mode)")

    # gradients: masked negatives get exactly zero gradient, the loss is differentiable
    s_out = torch.randn(2, C, 4, 4, requires_grad=True)
    loss, _ = make(intra_neg=True, fn_threshold=-2.)._pixelwise_contrastive_loss(s_out, t_out)
    assert loss.item() == 0. or abs(loss.item()) < 1e-6, loss  # every negative removed -> only the positive
    loss, _ = make(intra_neg=True, fn_threshold=0.2)._pixelwise_contrastive_loss(s_out, t_out)
    loss.backward()
    assert torch.isfinite(s_out.grad).all() and s_out.grad.abs().sum() > 0
    print("[ok] all-masked -> loss 0; gradients finite")

    # queue modes: number / norm of enqueued keys, circular pointer
    t = torch.randn(3, C, 4, 4)
    for mode, per_img in (("pooled", 1), ("pixel", 4), ("both", 5)):
        m = make(queue_mode=mode, queue_pixels=4)
        keys = m._queue_keys(t)
        assert keys.shape == (3 * per_img, C), (mode, keys.shape)
        assert torch.allclose(keys.norm(dim=1), torch.ones(len(keys)), atol=1e-5)
        if mode == "pixel":  # every sampled key must be one of that image's (normalised) teacher pixels
            tp = F.normalize(t.flatten(2), dim=1)
            for n in range(3):
                for k in keys[n * 4:(n + 1) * 4]:
                    assert (tp[n].T @ k).max() > 1 - 1e-5
        for _ in range(3):
            m._dequeue_and_enqueue(keys)
        assert int(m.queue_ptr) == (3 * 3 * per_img) % K
    print("[ok] queue modes pooled/pixel/both enqueue 1/P/P+1 normalised keys per image; pointer wraps")

    # full forward/backward, every DN component on, both pairing modes
    for pm in ("same", "cross"):
        m = make(queue_mode="both", intra_neg=True, fn_threshold=0.5, pair_mode=pm).train()
        m2 = make(queue_mode="pixel", soft_pos=True, pair_mode=pm,
                  region_weight=1.0 if pm == "same" else 0.0).train()
        out2 = m2(torch.randn(4, 3, 16, 16), torch.randn(4, 3, 16, 16))
        out2["loss"].backward()
        assert (pm == "same") == ("region_loss" in out2), out2
        out = m(torch.randn(4, 3, 16, 16), torch.randn(4, 3, 16, 16))
        out["loss"].backward()
        assert not m.teacher.training
        print(f"[ok] forward/backward pair_mode={pm}:", {k: round(float(v), 3) for k, v in out.items()})
    print("ALL PCD-DN TESTS PASSED")


if __name__ == "__main__":
    main()
