"""Stored-embedding access and evaluation protocols built on it."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

E = "/work/emb"


def bb_suffix() -> str:
    """Embedding files of backbones other than the default carry the suffix __<backbone> (env AIFR_BB)."""
    bb = os.environ.get("AIFR_BB", "")
    return f"__{bb}" if bb else ""


def lfw_path(name: str) -> str:
    return f"{E}/lfwfam_{name}{bb_suffix()}.npz"


def load(ds: str, mode: str = "sum") -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(f"{E}/{ds}.csv")
    z = np.load(f"{E}/{ds}{bb_suffix()}.npz")
    o, f = z["orig"].astype(np.float32), z["flip"].astype(np.float32)
    x = o + f if mode == "sum" else o
    n = np.linalg.norm(x, axis=1, keepdims=True); n[n == 0] = 1  # rows never embedded stay zero
    return df, x / n


def cacd_split(df: pd.DataFrame, dev_frac: float = 0.1, seed: int = 0, exclude_names=()) -> tuple[np.ndarray, np.ndarray]:
    """Identity-disjoint train/dev split of CACD. Returns boolean masks (train, dev)."""
    names = np.array(sorted(set(df.name) - set(exclude_names)))
    rng = np.random.default_rng(seed)
    dev_names = set(rng.choice(names, size=int(round(dev_frac * len(names))), replace=False))
    dev = df.name.isin(dev_names).values
    train = (~dev) & (~df.name.isin(set(exclude_names)).values)
    return train, dev


def dev_pairs(df: pd.DataFrame, mask: np.ndarray, n_folds: int = 10, per_id: int = 30, seed: int = 0) -> pd.DataFrame:
    """Verification pairs on held-out identities, LFW-style folds that are identity-disjoint.

    Positives: per identity up to `per_id` pairs, sampled to spread over age-gap bands.
    Negatives: same count, each drawn within the fold, with the impostor image's age within +/-5 years
    of the anchor (age-matched, as in CACD-VS where negatives are not trivially separable by age).
    """
    rng = np.random.default_rng(seed)
    sub = df[mask].reset_index().rename(columns={"index": "idx"})
    names = np.array(sorted(sub.name.unique())); rng.shuffle(names)
    fold_of = {n: i % n_folds for i, n in enumerate(names)}
    sub["fold"] = sub.name.map(fold_of)
    rows = []
    bands = [(0, 5), (5, 10), (10, 20), (20, 30), (30, 200)]
    for n, g in sub.groupby("name"):
        idx = g.idx.values; ages = g.age.values
        if len(idx) < 2:
            continue
        i, j = np.triu_indices(len(idx), 1)
        gap = np.abs(ages[i] - ages[j])
        chosen = []
        quota = max(1, per_id // len(bands))
        for lo, hi in bands:
            cand = np.where((gap >= lo) & (gap < hi))[0]
            if len(cand):
                chosen += list(rng.choice(cand, size=min(quota, len(cand)), replace=False))
        rest = np.setdiff1d(np.arange(len(i)), chosen)
        extra = per_id - len(chosen)
        if extra > 0 and len(rest):
            chosen += list(rng.choice(rest, size=min(extra, len(rest)), replace=False))
        for c in chosen:
            rows.append((idx[i[c]], idx[j[c]], 1, fold_of[n]))
    n_pos = len(rows)
    by_fold = {k: g for k, g in sub.groupby("fold")}
    for a, _, _, k in list(rows):
        g = by_fold[k]
        age_a = df.age.values[a]; name_a = df.name.values[a]
        cand = g[(g.name != name_a) & ((g.age - age_a).abs() <= 5)]
        if len(cand) == 0:
            cand = g[g.name != name_a]
        if len(cand) == 0:  # fold holds a single identity (tiny dev sets only)
            cand = sub[sub.name != name_a]
        b = int(cand.idx.values[rng.integers(len(cand))])
        rows.append((a, b, 0, k))
    p = pd.DataFrame(rows, columns=["a", "b", "label", "fold"])
    p["gap"] = np.abs(df.age.values[p.a] - df.age.values[p.b])
    p["min_age"] = np.minimum(df.age.values[p.a], df.age.values[p.b])
    assert p.label.sum() == n_pos
    return p


def cross_age_rank1(x: np.ndarray, ids: np.ndarray, ages: np.ndarray, min_gap: int = 0) -> tuple[float, int]:
    """Rank-1 identification, leave-one-image-out. The gallery excludes same-identity images whose age is
    within `min_gap` years of the probe, so a hit requires matching across at least `min_gap` years.
    Probes without such a mate are skipped."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _, idn = np.unique(np.asarray(ids, dtype=object), return_inverse=True)
    X = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(dev)
    I = torch.from_numpy(idn).to(dev); A = torch.from_numpy(np.asarray(ages, dtype=np.float32)).to(dev)
    hit = np.zeros(len(x), bool); has_mate = np.zeros(len(x), bool)
    for s0 in range(0, len(x), 4096):
        S = X[s0:s0 + 4096] @ X.T
        same = I[s0:s0 + 4096, None] == I[None, :]
        near = (A[s0:s0 + 4096, None] - A[None, :]).abs() < min_gap
        r = torch.arange(s0, min(s0 + 4096, len(x)), device=dev)
        S[torch.arange(len(r), device=dev), r] = -float("inf")
        S[same & near] = -float("inf")
        same[torch.arange(len(r), device=dev), r] = False
        has_mate[s0:s0 + 4096] = (same & ~near).any(1).cpu().numpy()
        nn = S.argmax(1)
        hit[s0:s0 + 4096] = (I[nn] == I[s0:s0 + 4096]).cpu().numpy()
    return float(hit[has_mate].mean()), int(has_mate.sum())
