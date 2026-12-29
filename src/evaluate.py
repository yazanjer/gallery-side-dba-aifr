"""Development-set measures for Study 3 (test corpora are only embedded here, never scored; see jobs/final_test).

Per embedding set:
  B3FD-dev, CACD-dev  hard all-pairs protocol of Study 1 (genuine: all same-identity pairs; impostor: all
                      cross-identity pairs among <= 6,000 images): TAR at FAR 1e-4 / 1e-5, also for genuine pairs
                      with age gap >= 20 years and pairs involving a child (< 13 years); rank-1 with the
                      same-identity gallery restricted to images >= 20 years away.
  AgeDB-30, CALFW     10-fold protocol accuracy and TAR at FAR 1e-3 (age-gap benchmarks).
  LFW                 10-fold accuracy and TAR at FAR 1e-3 (forgetting check: general verification).
Each set is also scored after DBA (k = 5, pool = the set itself), the Study 1 training-free method, so that
complementarity can be read from the same table.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.environ.get("HARNESS", "harness") + "/src")
from aifr import data, metrics  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def dba(x: np.ndarray, k: int = 5) -> np.ndarray:
    """Study 1 DBA: x_i <- norm(x_i + sum_j s_ij^3 x_j) over the k nearest other images of the pool."""
    X = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(DEV); out = torch.empty_like(X)
    for s0 in range(0, len(X), 4096):
        S = X[s0:s0 + 4096] @ X.T
        r = torch.arange(s0, min(s0 + 4096, len(X)), device=DEV); S[torch.arange(len(r), device=DEV), r] = -2
        v, i = S.topk(k, dim=1)
        y = X[s0:s0 + 4096] + (v.clamp(min=0) ** 3)[..., None].mul(X[i]).sum(1)
        out[s0:s0 + 4096] = torch.nn.functional.normalize(y, dim=1)
    return out.cpu().numpy()


def hard_allpairs(x, ids, ages, prefix, n_imp=6000, seed=0):
    rng = np.random.default_rng(seed)
    _, idn = np.unique(np.asarray(ids, dtype=object), return_inverse=True)
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(DEV)
    sel = np.sort(rng.choice(len(x), size=min(n_imp, len(x)), replace=False))
    st = torch.from_numpy(sel).to(DEV); It = torch.from_numpy(idn).to(DEV)
    S = xt[st] @ xt[st].T
    diff = It[st][:, None] != It[st][None, :]
    tri = torch.triu(torch.ones(len(st), len(st), dtype=torch.bool, device=DEV), 1)
    negs = np.sort(S[diff & tri].float().cpu().numpy())[::-1]
    order = np.argsort(idn, kind="stable"); cuts = np.flatnonzero(np.diff(idn[order])) + 1
    A, B = [], []
    for g in np.split(order, cuts):
        if len(g) > 1:
            i, j = np.triu_indices(len(g), 1); A.append(g[i]); B.append(g[j])
    A = np.concatenate(A); B = np.concatenate(B)
    pos = (xt[torch.from_numpy(A).to(DEV)] * xt[torch.from_numpy(B).to(DEV)]).sum(-1).cpu().numpy()
    gap = np.abs(ages[A] - ages[B]); mn = np.minimum(ages[A], ages[B])
    r = {}
    for far, tag in ((1e-4, "1e-4"), (1e-5, "1e-5")):
        k = int(np.floor(far * len(negs))); tau = np.nextafter(negs[k], np.inf)
        r[f"{prefix}tar{tag}"] = 100 * float((pos >= tau).mean())
        for m, sub in (((gap >= 20), "gap>=20"), ((mn < 13), "child")):
            if m.sum() >= 30:
                r[f"{prefix}tar{tag}[{sub}]"] = 100 * float((pos[m] >= tau).mean())
    r[f"{prefix}n_gen"] = len(pos); r[f"{prefix}n_gen[gap>=20]"] = int((gap >= 20).sum())
    return r


def corpus(x, ids, ages, prefix):
    r = hard_allpairs(x, ids, ages, prefix)
    v, n = data.cross_age_rank1(x, ids, ages, 20)
    if n >= 30:
        r[f"{prefix}rank1_gap>=20"] = 100 * v; r[f"{prefix}rank1_gap>=20_n"] = n
    return r


def pairs(x, lab, prefix):
    n = len(lab); s = np.sum(x[:n] * x[n:], 1)
    return {f"{prefix}acc": 100 * metrics.kfold_accuracy(s, lab, np.arange(n) * 10 // n)[0],
            f"{prefix}tar1e-3": 100 * metrics.tar_at_far(s, lab, 1e-3)}


def dev_metrics(emb: dict, meta: dict) -> dict:
    """emb[name] = L2-normalised (n, d) embeddings; meta[name] = (ids, ages) for corpora, labels for pair sets."""
    r = {}
    for name, x in emb.items():
        for tag, xx in (("", x), ("dba_", dba(x))):
            if name in ("b3fd_dev", "cacd_dev"):
                ids, ages = meta[name]; r.update(corpus(xx, ids, ages, f"{tag}{name}_"))
            else:
                r.update(pairs(xx, meta[name], f"{tag}{name}_"))
    return r
