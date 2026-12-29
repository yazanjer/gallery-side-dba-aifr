"""Objective terms of Table 1 (identity is MarginHead in module.py)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def preservation(e, z):
    return (1 - F.cosine_similarity(e, z, dim=1)).mean()


def _center(K):
    n = K.shape[0]
    H = torch.eye(n, device=K.device) - 1.0 / n
    return H @ K @ H


def _rbf(X, sigma=None):
    d = torch.cdist(X, X).pow(2)
    if sigma is None:
        sigma2 = d.detach()[d.detach() > 0].median().clamp_min(1e-6)
    else:
        sigma2 = torch.tensor(sigma ** 2, device=X.device)
    return torch.exp(-d / (2 * sigma2))


def hsic(X, Y):
    """Biased HSIC estimator with RBF kernels and median-heuristic bandwidths (Gretton et al. 2005)."""
    n = X.shape[0]
    Kx, Ky = _rbf(X), _rbf(Y)
    return (_center(Kx) * Ky).sum() / (n - 1) ** 2


def linear_dependence(X, Y):
    """Squared Frobenius norm of the cross-covariance between standardised X and Y (linear criterion)."""
    Xc = (X - X.mean(0)) / (X.std(0) + 1e-6)
    Yc = (Y - Y.mean(0)) / (Y.std(0) + 1e-6)
    C = Xc.T @ Yc / (X.shape[0] - 1)
    return C.pow(2).sum() / C.numel()


def coral_loss(logits, age_bin, n_bins):
    """Ordinal regression (CORAL): K-1 cumulative binary tasks age > k."""
    levels = (age_bin[:, None] > torch.arange(n_bins - 1, device=logits.device)[None, :]).float()
    return F.binary_cross_entropy_with_logits(logits, levels)


def interval_alignment(e, ident, age, alpha=0.1):
    """Pull together same-identity pairs in the batch, weighted by 1 + alpha * |age gap|."""
    en = F.normalize(e)
    S = en @ en.T
    same = ident[:, None] == ident[None, :]
    eye = torch.eye(len(e), dtype=torch.bool, device=e.device)
    pos = same & ~eye
    if pos.sum() == 0:
        return e.sum() * 0
    gap = (age[:, None] - age[None, :]).abs().float()
    w = (1 + alpha * gap) * pos
    return ((1 - S) * w).sum() / w.sum()
