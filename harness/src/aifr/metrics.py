"""Evaluation measures of the proposal (Section 2.4.3 and 3.5.3).

All functions take cosine scores and labels as NumPy arrays and are deterministic.
"""
from __future__ import annotations

import numpy as np


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return np.sum(a * b, axis=1)


def best_threshold(s: np.ndarray, y: np.ndarray) -> float:
    """Threshold maximising accuracy on (s, y); candidates are midpoints of sorted scores."""
    order = np.sort(np.unique(s))
    cands = np.concatenate([[order[0] - 1e-6], (order[1:] + order[:-1]) / 2, [order[-1] + 1e-6]])
    # vectorised accuracy over candidates
    pos = y == 1
    s_pos = np.sort(s[pos]); s_neg = np.sort(s[~pos])
    tp = len(s_pos) - np.searchsorted(s_pos, cands, side="left")
    tn = np.searchsorted(s_neg, cands, side="left")
    acc = (tp + tn) / len(y)
    return float(cands[int(np.argmax(acc))])


def kfold_accuracy(s: np.ndarray, y: np.ndarray, fold: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Per-fold threshold estimated on the other folds and applied to the held-out fold.

    Returns mean accuracy over folds, the per-fold accuracies, and per-pair correctness c_i.
    """
    folds = np.unique(fold)
    accs = []
    correct = np.zeros(len(s), dtype=bool)
    for k in folds:
        te = fold == k
        t = best_threshold(s[~te], y[~te])
        pred = s[te] >= t
        correct[te] = pred == (y[te] == 1)
        accs.append(correct[te].mean())
    accs = np.array(accs)
    return float(accs.mean()), accs, correct


def tar_at_far(s: np.ndarray, y: np.ndarray, far: float) -> float:
    """TAR at tau_alpha = min{tau : FAR(tau) <= alpha}."""
    neg = np.sort(s[y == 0])[::-1]
    pos = s[y == 1]
    n_allowed = int(np.floor(far * len(neg)))
    # threshold strictly above the (n_allowed+1)-th highest impostor score
    if n_allowed >= len(neg):
        tau = -np.inf
    else:
        tau = np.nextafter(neg[n_allowed], np.inf)
    return float(np.mean(pos >= tau))


def rank1_loo(emb: np.ndarray, ids: np.ndarray) -> tuple[float, np.ndarray]:
    """Leave-one-image-out rank-1 identification (FG-NET protocol). Returns R1 and per-probe hits."""
    e = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    sim = e @ e.T
    np.fill_diagonal(sim, -np.inf)
    nn = np.argmax(sim, axis=1)
    hit = ids[nn] == ids
    return float(hit.mean()), hit


def stratum_stats(correct: np.ndarray, strata: np.ndarray, mids: dict, B: int = 2000, seed: int = 0) -> dict:
    """Per-stratum accuracy with percentile bootstrap CI, plus dispersion D and slope beta."""
    rng = np.random.default_rng(seed)
    out = {}
    for k in sorted(np.unique(strata)):
        c = correct[strata == k].astype(float)
        boots = rng.choice(c, size=(B, len(c)), replace=True).mean(axis=1) if len(c) else np.array([np.nan])
        out[k] = dict(n=int(len(c)), acc=float(c.mean()) if len(c) else float("nan"),
                      lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)))
    ks = [k for k in out if out[k]["n"] > 0]
    p = np.array([out[k]["acc"] for k in ks]); g = np.array([mids[k] for k in ks], dtype=float)
    D = float(p.max() - p.min()) if len(p) else float("nan")
    beta = float(np.sum((g - g.mean()) * (p - p.mean())) / np.sum((g - g.mean()) ** 2)) if len(p) > 1 else float("nan")
    return dict(strata=out, D=D, beta=beta)


GAP_BANDS = [(0, 5, "<5"), (5, 10, "5-10"), (10, 20, "10-20"), (20, 30, "20-30"), (30, 200, ">30")]
GAP_MIDS = {"<5": 2.5, "5-10": 7.5, "10-20": 15.0, "20-30": 25.0, ">30": 35.0}


def gap_band(gap: np.ndarray) -> np.ndarray:
    out = np.empty(len(gap), dtype=object)
    for lo, hi, name in GAP_BANDS:
        out[(gap >= lo) & (gap < hi)] = name
    return out
