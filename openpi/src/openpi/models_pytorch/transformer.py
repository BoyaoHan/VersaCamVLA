# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Derived from LVSM (https://github.com/Haian-Jin/LVSM); see THIRD_PARTY_NOTICES.md at the repository root.
# Copyright (c) 2025 Haian Jin. Created for the LVSM project (ICLR 2025).
"""LVSM blocks with the local pi05 xFormers FlashAttention V2 backend."""
# ruff: noqa: N801, FBT002
# Keep Stage I constructor and parameter names for checkpoint compatibility.

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)
        return normalized.to(x.dtype) * self.weight.to(x.dtype)


class MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=4, bias=False, dropout=0.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio), bias=bias),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim, bias=bias),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.mlp(x)


class QK_Norm_SelfAttention(nn.Module):
    def __init__(
        self, dim, head_dim, qkv_bias=False, fc_bias=False, attn_dropout=0.0, fc_dropout=0.0, use_qk_norm=True
    ):
        super().__init__()
        if head_dim <= 0 or dim % head_dim:
            raise ValueError("Transformer width must be divisible by a positive head dimension")
        self.head_dim = head_dim
        self.num_heads = dim // head_dim
        self.attn_dropout = attn_dropout
        self.to_qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.fc = nn.Linear(dim, dim, bias=fc_bias)
        self.attn_fc_dropout = nn.Dropout(fc_dropout)
        self.use_qk_norm = use_qk_norm
        if use_qk_norm:
            self.q_norm = RMSNorm(head_dim)
            self.k_norm = RMSNorm(head_dim)

    def forward(self, x, attn_mask=None):
        batch, length, width = x.shape
        q, k, v = (
            part.reshape(batch, length, self.num_heads, self.head_dim) for part in self.to_qkv(x).chunk(3, dim=-1)
        )
        if self.use_qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        dropout = self.attn_dropout if self.training else 0.0
        if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
            import xformers.ops as xops

            attended = xops.memory_efficient_attention(
                q,
                k,
                v,
                attn_bias=attn_mask,
                p=dropout,
                op=(xops.fmha.flash.FwOp, xops.fmha.flash.BwOp),
            )
        else:
            # FA2 requires CUDA half/BF16; retain CPU/FP32 diagnostic support.
            attended = F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=attn_mask,
                dropout_p=dropout,
            ).transpose(1, 2)
        attended = attended.reshape(batch, length, width)
        return self.attn_fc_dropout(self.fc(attended))


class QK_Norm_TransformerBlock(nn.Module):
    def __init__(
        self,
        dim,
        head_dim,
        ln_bias=False,
        attn_qkv_bias=False,
        attn_dropout=0.0,
        attn_fc_bias=False,
        attn_fc_dropout=0.0,
        mlp_ratio=4,
        mlp_bias=False,
        mlp_dropout=0.0,
        use_qk_norm=True,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, bias=ln_bias)
        self.attn = QK_Norm_SelfAttention(
            dim,
            head_dim,
            qkv_bias=attn_qkv_bias,
            fc_bias=attn_fc_bias,
            attn_dropout=attn_dropout,
            fc_dropout=attn_fc_dropout,
            use_qk_norm=use_qk_norm,
        )
        self.norm2 = nn.LayerNorm(dim, bias=ln_bias)
        self.mlp = MLP(dim, mlp_ratio, bias=mlp_bias, dropout=mlp_dropout)

    def forward(self, x, attn_mask=None):
        x = x + self.attn(self.norm1(x), attn_mask=attn_mask)
        return x + self.mlp(self.norm2(x))
