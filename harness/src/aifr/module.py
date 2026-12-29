"""Post-hoc modules g_theta acting on frozen 512-d embeddings (no gradient enters the backbone).

Variants (pilot P2):
  linear   - z' = z + W z            (control; zero-initialised; 512*512 = 262k params, or low-rank r)
  mlp      - z' = z + W2 gelu(W1 z)  (residual bottleneck, rank r; 2*512*r params, ~98k at r=96)
  split    - identity branch as `mlp`, plus an age branch a = A2 gelu(A1 z) of width d_a used by the
             ordinal and independence terms (age branch is training-time only for verification but
             is counted in the parameter share).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Residual(nn.Module):
    def __init__(self, dim=512, rank=96, kind="mlp"):
        super().__init__()
        self.kind = kind
        if kind == "linear":
            self.down = nn.Linear(dim, rank, bias=False)
            self.up = nn.Linear(rank, dim, bias=False)
        else:
            self.down = nn.Linear(dim, rank)
            self.up = nn.Linear(rank, dim)
        nn.init.zeros_(self.up.weight)
        if self.up.bias is not None:
            nn.init.zeros_(self.up.bias)

    def forward(self, z):
        h = self.down(z)
        if self.kind != "linear":
            h = F.gelu(h)
        return z + self.up(h)


class AgeInvModule(nn.Module):
    def __init__(self, dim=512, rank=96, kind="mlp", age_dim=32, n_age_bins=0):
        super().__init__()
        self.idb = Residual(dim, rank, "linear" if kind == "linear" else "mlp")
        self.split = kind == "split"
        if self.split:
            self.age = nn.Sequential(nn.Linear(dim, age_dim), nn.GELU(), nn.Linear(age_dim, age_dim))
        # ordinal head (CORAL): shared weight, K-1 biases; training-time only
        self.n_bins = n_age_bins
        if n_age_bins:
            src = age_dim if self.split else dim
            self.ord_w = nn.Linear(src, 1, bias=False)
            self.ord_b = nn.Parameter(torch.linspace(1, -1, n_age_bins - 1))

    def forward(self, z):
        e = self.idb(z)
        a = self.age(z) if self.split else None
        return e, a

    def ordinal_logits(self, feat):
        return self.ord_w(feat) + self.ord_b

    def deploy_params(self):
        n = sum(p.numel() for p in self.idb.parameters())
        if self.split:
            n += sum(p.numel() for p in self.age.parameters())
        return n


class MarginHead(nn.Module):
    """ArcFace additive angular margin classifier (training-time only)."""

    def __init__(self, dim, n_cls, s=32.0, m=0.3):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_cls, dim) * 0.01)
        self.s, self.m = s, m

    def forward(self, e, y):
        cos = F.linear(F.normalize(e), F.normalize(self.W)).clamp(-1 + 1e-6, 1 - 1e-6)
        theta = torch.acos(cos.gather(1, y[:, None]))
        tgt = torch.cos(theta + self.m)
        logits = cos.scatter(1, y[:, None], tgt) * self.s
        return F.cross_entropy(logits, y)
