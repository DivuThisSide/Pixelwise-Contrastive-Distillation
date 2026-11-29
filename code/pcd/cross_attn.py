"""Cross-attention distillation block (project novelty 2: the student "looks at" the teacher).

Decoder-style cross-attention appended to the student pipeline, after the projection head and the PCD MHSA:

    student backbone -> projection head phi -> [MHSA] -> CrossAttn2d(q = student, k/v = teacher) -> loss vs t

  * queries : student pixel tokens (output_dim, 256-d)
  * keys/values (``kv_source``):
      "backbone" (default): the teacher's RAW backbone feature map (2048-d for R50, before the SpatialAdaptor head).
                The loss target t = SpatialAdaptor(raw) is a different tensor, so the block cannot copy the target
                verbatim -- but t is a fixed 2-layer function of raw, so a learned value projection CAN partly
                reproduce it. That partial shortcut is exactly what the CKA diagnostic (tools/cka_analysis.py) and
                the fresh-block control (tools/xattn_control.py) measure.
      "target": the loss target t itself (positive control for the shortcut: copying is trivially possible).
  * K/V tokens are L2-normalised per pixel first (raw ReLU features are large and unbounded; queries come from a
    256-d head), and detached: no gradient can ever reach the teacher.
  * residual: out = x + drop_mask * proj(attn). ``proj`` is zero-initialised by default, so the block starts as an
    exact identity and pcd_xattn starts from the same function as vanilla PCD.
  * ``drop`` (scheduled-sampling style, an anti-shortcut variant): during training each sample skips the
    cross-attention path with probability ``drop``; the student must then match t without peeking.
  * all projections are 1x1 convs so ``pcd.optimizer.split_params`` puts them in the LARS groups.
  * discarded for fine-tuning like the MHSA: tools/export_backbone.py keeps only student.0 (the backbone).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttn2d(nn.Module):
    needs_teacher_kv = True

    def __init__(self, dim=256, kv_dim=2048, num_heads=8, head_dim=64, drop=0.0, zero_init=True,
                 kv_source="backbone"):
        super().__init__()
        assert kv_source in ("backbone", "target")
        assert 0.0 <= drop < 1.0
        self.num_heads, self.head_dim, self.drop, self.kv_source = num_heads, head_dim, drop, kv_source
        inner = num_heads * head_dim
        self.q = nn.Conv2d(dim, inner, 1, bias=True)
        self.kv = nn.Conv2d(kv_dim, inner * 2, 1, bias=True)
        self.proj = nn.Conv2d(inner, dim, 1, bias=True)
        if zero_init:
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)
        self.last_ratio = None  # ||attention branch|| / ||x||, for monitoring how much the block contributes

    def attention(self, x, kv):
        """The cross-attention branch alone (before the residual / drop mask)."""
        n, _, h, w = x.shape
        if kv.shape[-2:] != (h, w):
            kv = F.interpolate(kv, size=(h, w), mode="bilinear", align_corners=False)
        kv = F.normalize(kv.detach().to(x.dtype), dim=1)
        q = self.q(x).view(n, self.num_heads, self.head_dim, h * w).transpose(2, 3)          # n, heads, hw, hd
        k, v = self.kv(kv).view(n, 2, self.num_heads, self.head_dim, -1).transpose(3, 4).unbind(1)
        out = F.scaled_dot_product_attention(q, k, v)                                         # n, heads, hw, hd
        return self.proj(out.transpose(2, 3).reshape(n, self.num_heads * self.head_dim, h, w))

    def forward(self, x, kv):
        a = self.attention(x, kv)
        with torch.no_grad():
            self.last_ratio = (a.float().flatten(1).norm(dim=1) /
                               x.float().flatten(1).norm(dim=1).clamp(min=1e-6)).mean()
        if self.training and self.drop > 0:
            keep = (torch.rand(x.shape[0], 1, 1, 1, device=x.device) >= self.drop).to(a.dtype)
            a = a * keep
        return x + a

    def extra_repr(self):
        return (f"heads={self.num_heads}, head_dim={self.head_dim}, kv_source={self.kv_source}, "
                f"drop={self.drop}, residual=True")
