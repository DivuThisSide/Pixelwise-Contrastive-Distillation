"""Multi-head self-attention plug-in for the PCD student (paper Sec. 3.1 / 3.2).

Paper spec (Huang & Guo, ICCV'23, Sec. 3.2 "Student"):
  * appended to the end of the student's projection head phi;
  * no position encoding;
  * 8 heads, each with an embedding dimension of 64;
  * each pixel of the input feature map is a token;
  * the attention values of all heads are concatenated and projected by a
    1x1 conv layer back to the input dimension;
  * its output is what the contrastive distillation loss is computed on.
  * used only during pre-training; discarded for fine-tuning.

All projections are 1x1 convs (not nn.Linear / nn.MultiheadAttention) so that
``pcd.optimizer.split_params`` picks them up for LARS.
"""
import torch.nn as nn
import torch.nn.functional as F


class MHSA2d(nn.Module):
    def __init__(self, dim=256, num_heads=8, head_dim=64, residual=False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.residual = residual
        inner = num_heads * head_dim
        self.qkv = nn.Conv2d(dim, inner * 3, kernel_size=1, bias=True)
        self.proj = nn.Conv2d(inner, dim, kernel_size=1, bias=True)

    def forward(self, x):
        n, _, h, w = x.shape
        # (N, 3*heads*hd, H, W) -> 3 x (N, heads, HW, hd)
        qkv = self.qkv(x).view(n, 3, self.num_heads, self.head_dim, h * w)
        q, k, v = qkv.permute(1, 0, 2, 4, 3).unbind(0)
        out = F.scaled_dot_product_attention(q, k, v)  # softmax(qk^T/sqrt(hd)) v
        out = out.transpose(2, 3).reshape(n, self.num_heads * self.head_dim, h, w)
        out = self.proj(out)
        return x + out if self.residual else out

    def extra_repr(self):
        return f"heads={self.num_heads}, head_dim={self.head_dim}, residual={self.residual}, pos_enc=None"
