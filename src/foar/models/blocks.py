"""Shared transformer building blocks and 3D positional encodings."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def posenc_3d(coords: torch.Tensor, dim: int, max_grid: int) -> torch.Tensor:
    """Sinusoidal 3D positional encoding for arbitrary ``dim``.

    coords: (M,3) integer voxel coords; max_grid: resolution to normalize against.
    Builds sin/cos features per axis at the largest multiple-of-6 width <= a
    ceiling, then truncates to exactly ``dim`` channels.
    """
    device = coords.device
    d6 = ((dim + 5) // 6) * 6        # round up to a multiple of 6
    d_axis = d6 // 3
    half = d_axis // 2
    pos = coords.float() / max_grid  # (M,3) in [0,1)
    freqs = torch.exp(
        torch.arange(half, device=device).float() * (-math.log(10000.0) / max(half - 1, 1))
    )  # (half,)
    out = []
    for a in range(3):
        ang = pos[:, a:a + 1] * freqs[None, :] * (2 * math.pi)  # (M,half)
        out.append(torch.cat([torch.sin(ang), torch.cos(ang)], dim=1))  # (M,d_axis)
    return torch.cat(out, dim=1)[:, :dim].contiguous()  # (M,dim)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.hd = dim // heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.drop = dropout

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B,L,D) or (1,L,D) for packed; attn_mask: (L,L) or (B,1,L,L) bool, True=keep
        B, L, D = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B,heads,L,hd)
        am = None
        if attn_mask is not None:
            am = attn_mask if attn_mask.dim() == 4 else attn_mask[None, None]
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=am, dropout_p=self.drop if self.training else 0.0)
        out = out.transpose(1, 2).reshape(B, L, D)
        return self.proj(out)


class CrossAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.hd = dim // heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        M = ctx.shape[1]
        q = self.q(x).reshape(B, L, self.heads, self.hd).transpose(1, 2)
        kv = self.kv(ctx).reshape(B, M, 2, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, kv[0], kv[1])
        out = out.transpose(1, 2).reshape(B, L, D)
        return self.proj(out)


class Mlp(nn.Module):
    def __init__(self, dim: int, ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        h = int(dim * ratio)
        self.fc1 = nn.Linear(dim, h)
        self.fc2 = nn.Linear(h, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0,
                 dropout: float = 0.0, cross: bool = False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SelfAttention(dim, heads, dropout)
        self.cross = cross
        if cross:
            self.norm_c = nn.LayerNorm(dim)
            self.cattn = CrossAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, mlp_ratio, dropout)

    def forward(self, x, attn_mask=None, ctx=None):
        x = x + self.attn(self.norm1(x), attn_mask)
        if self.cross and ctx is not None:
            x = x + self.cattn(self.norm_c(x), ctx)
        x = x + self.mlp(self.norm2(x))
        return x


# octant offsets in z-order (ocnn key & 7 -> (x,y,z) where z is the LSB)
def octant_offsets(device=None) -> torch.Tensor:
    """(8,3) the (x,y,z) offset in {0,1}^3 for octant index 0..7, z-order.

    ocnn shuffled key interleaves bits as ...x y z..., z is LSB of each triple, so
    octant index k = (x<<2)|(y<<1)|z.
    """
    idx = torch.arange(8, device=device)
    x = (idx >> 2) & 1
    y = (idx >> 1) & 1
    z = idx & 1
    return torch.stack([x, y, z], dim=1).long()
