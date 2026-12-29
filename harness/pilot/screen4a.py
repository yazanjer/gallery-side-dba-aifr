"""Screen 4a (decided at the Screen 3 gate, 2026-11-04): training-free score-level methods on the frozen embedding.

Inductive (pairwise score, cohort taken from training identities only, no test image used):
  N  cohort score normalisation. Per-image cohort statistics against 20,000 training-identity images:
     ZT  mean/SD over the whole cohort (symmetric Z/T-norm);
     AS  adaptive S-norm, mean/SD over the top-K cohort scores of each image (K = 50, 200, 1000).

Transductive (reported separately; the evaluation images form an unlabelled pool, no labels used):
  Q  database-side augmentation: every embedding is replaced by the similarity-weighted mean (weight s^3)
     of itself and its top-k neighbours in the pool (k = 2, 5, 10). Scored with the same protocols.
  T  single-enrolment identification ("protocol T"): per dev identity the oldest image is the gallery
     entry; probes are the other images of the identity; long-gap probes are those at least G years
     younger than the gallery image (G = 20 for B3FD, 8 for CACD, whose span is under 10 years).
     Methods: plain cosine; DBA over gallery + probes; label propagation on a symmetric kNN graph of
     gallery + probes (Zhou et al. 2004 iteration F <- a W F + (1 - a) Y); and an age-gated variant whose
     graph keeps only edges between images at most 10 years apart (assumes age metadata for probes).

usage: python pilot/screen4a.py
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import screen3 as S3  # noqa: E402
from aifr import data  # noqa: E402

OUT = os.environ.get("OUT", "/tmp"); DEV = S3.DEV; E = data.E
STAGE = "screen4a"
GAP_T = {"b3fd": 20, "cacd": 8}


def T_(a):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(DEV)


# ------------------------------------------------------------------------------ cohort normalisation
def cohort_stats(x, C, K):
    """Per-image (mean, sd) of scores against cohort C; K=None uses the whole cohort."""
    out = np.zeros((len(x), 2), np.float32); Ct = T_(C)
    for s0 in range(0, len(x), 4096):
        s = T_(x[s0:s0 + 4096]) @ Ct.T
        if K is not None:
            s = s.topk(K, dim=1).values
        out[s0:s0 + 4096, 0] = s.mean(1).cpu().numpy(); out[s0:s0 + 4096, 1] = s.std(1).clamp_min(1e-4).cpu().numpy()
    return out


class SNorm:
    """s' = ((s - mu_a)/sd_a + (s - mu_b)/sd_b) / 2; per-image statistics travel in the a_hat slot."""

    def __call__(self, xa, xb, sa, sb):
        s = xa @ xb.T
        return 0.5 * ((s - sa[:, :1]) / sa[:, 1:2] + (s - sb[None, :, 0]) / sb[None, :, 1])

    def paired(self, xa, xb, sa, sb):
        s = (xa * xb).sum(-1)
        return 0.5 * ((s - sa[:, 0]) / sa[:, 1] + (s - sb[:, 0]) / sb[:, 1])


def path_N(S, lfw, sets, rows):
    rng = np.random.default_rng(0)
    pool = np.concatenate([v["x"][v["tr_all"]] for v in S.values()])
    C = pool[rng.choice(len(pool), size=min(20000, len(pool)), replace=False)]
    for K in (None, 50, 200, 1000):
        t = time.time()
        st = {k: cohort_stats(v["x"], C, K) for k, v in S.items()}
        lst = {k: cohort_stats(v["x"], C, K) for k, v in lfw.items()}
        r = S3.evaluate(S, sets, lfw, {k: v["x"] for k, v in S.items()}, {k: v["x"] for k, v in lfw.items()},
                        a_hat=st, la_hat=lst, scorer=SNorm())
        r.update(protocol_T(S, "plain", scorer=SNorm(), stats=st))
        rows.append(dict(config=f"N_{'ZT' if K is None else f'AS{K}'}", family="inductive", seed=0,
                         train_sec=round(time.time() - t, 1), **r))
        flush(rows, rows[-1]["config"], r)


# ------------------------------------------------------------------------------------- transductive
def knn(x, k):
    """Top-k neighbours (excluding self) and their cosine scores."""
    X = T_(x); I = np.zeros((len(x), k), np.int64); V = np.zeros((len(x), k), np.float32)
    for s0 in range(0, len(x), 4096):
        s = X[s0:s0 + 4096] @ X.T
        s[torch.arange(s.shape[0], device=DEV), torch.arange(s0, s0 + s.shape[0], device=DEV)] = -2
        v, i = s.topk(k, dim=1); I[s0:s0 + 4096] = i.cpu().numpy(); V[s0:s0 + 4096] = v.cpu().numpy()
    return I, V


def dba(x, k):
    if k == 0:
        return x
    I, V = knn(x, k)
    w = np.clip(V, 0, None) ** 3
    y = x + np.einsum("nk,nkd->nd", w, x[I])
    return (y / np.linalg.norm(y, axis=1, keepdims=True)).astype(np.float32)


def label_prop(x, gal_idx, gal_lab, n_cls, k, alpha, ages=None, max_age_gap=None, iters=30):
    """Zhou et al. (2004) propagation on a symmetric kNN graph of the pool; returns class scores per node."""
    n = len(x); I, V = knn(x, k)
    rows_ = np.repeat(np.arange(n), k); cols = I.ravel(); w = np.clip(V.ravel(), 0, None) ** 3
    if max_age_gap is not None:
        keep = np.abs(ages[rows_] - ages[cols]) <= max_age_gap
        rows_, cols, w = rows_[keep], cols[keep], w[keep]
    idx = torch.from_numpy(np.stack([np.r_[rows_, cols], np.r_[cols, rows_]])).to(DEV)
    W = torch.sparse_coo_tensor(idx, T_(np.r_[w, w]), (n, n)).coalesce()
    d = torch.sparse.sum(W, 1).to_dense().clamp_min(1e-12) ** -0.5
    Y = torch.zeros(n, n_cls, device=DEV); Y[torch.from_numpy(gal_idx).to(DEV), torch.from_numpy(gal_lab).to(DEV)] = 1
    F_ = Y.clone()
    for _ in range(iters):
        F_ = alpha * d[:, None] * torch.sparse.mm(W, d[:, None] * F_) + (1 - alpha) * Y
    return F_


def protocol_T(S, method, k=0, alpha=0.9, gated=False, scorer=None, stats=None):
    r = {}
    for name, v in S.items():
        df = v["df"]; m = np.where(v["dv"])[0]
        sub = df.iloc[m]; ages = sub.age.values.astype(np.float32)
        gal = sub.groupby("name").age.idxmax()  # oldest image per identity (first if tied)
        gpos = np.searchsorted(m, gal.values)
        names = gal.index.values; cls = {n: i for i, n in enumerate(names)}
        y = sub.name.map(cls).values
        is_g = np.zeros(len(m), bool); is_g[gpos] = True
        probe = np.where(~is_g)[0]
        gap = ages[gpos[y[probe]]] - ages[probe]
        x = v["x"][m]
        if method == "plain":
            if scorer is None:
                s = T_(x[probe]) @ T_(x[gpos]).T
            else:
                st = T_(stats[name][m]); s = scorer(T_(x[probe]), T_(x[gpos]), st[probe], st[gpos])
            pred = s.argmax(1).cpu().numpy()
        elif method == "dba":
            xd = dba(x, k); pred = (T_(xd[probe]) @ T_(xd[gpos]).T).argmax(1).cpu().numpy()
        else:
            F_ = label_prop(x, gpos, np.arange(len(gpos)), len(gpos), k, alpha, ages, 10 if gated else None)
            pt = torch.from_numpy(probe).to(DEV)  # cosine to the gallery breaks ties and covers unreached nodes
            pred = (F_[pt] + 1e-3 * (T_(x[probe]) @ T_(x[gpos]).T)).argmax(1).cpu().numpy()
        hit = pred == y[probe]; lg = gap >= GAP_T[name]
        r[f"{name}_T_rank1_all"] = 100 * float(hit.mean())
        r[f"{name}_T_rank1_gap>={GAP_T[name]}"] = 100 * float(hit[lg].mean()) if lg.sum() else float("nan")
        r[f"{name}_T_n_gallery"] = len(gpos); r[f"{name}_T_n_longgap"] = int(lg.sum())
    return r


def path_Q(S, lfw, sets, rows):
    for k in (2, 5, 10):
        t = time.time()
        xs = {}
        for name, v in S.items():  # pool = that dev set's images; rows outside the dev mask are unused
            x = v["x"].copy(); m = v["dv"]; x[m] = dba(v["x"][m], k); xs[name] = x
        lx = {name: dba(v["x"], k) for name, v in lfw.items()}  # pool = all images of the benchmark
        r = S3.evaluate(S, sets, lfw, xs, lx)
        r.update(protocol_T(S, "dba", k=k))
        rows.append(dict(config=f"Q_dba_k{k}", family="transductive", seed=0, train_sec=round(time.time() - t, 1), **r))
        flush(rows, rows[-1]["config"], r)


def path_T(S, rows):
    for k in (5, 10, 20):
        for alpha in (0.5, 0.9):
            for gated in (False, True):
                t = time.time()
                r = protocol_T(S, "lp", k=k, alpha=alpha, gated=gated)
                rows.append(dict(config=f"T_lp_k{k}_a{alpha}{'_agegate' if gated else ''}",
                                 family="transductive" + ("+age-metadata" if gated else ""), seed=0,
                                 train_sec=round(time.time() - t, 1), **r))
                flush(rows, rows[-1]["config"], r)


# ------------------------------------------------------------------------------------------ driver
def flush(rows, tag, r):
    pd.DataFrame(rows).to_csv(f"{OUT}/{STAGE}.csv", index=False)
    print(tag, {k: round(v, 2) for k, v in r.items() if isinstance(v, float)}, flush=True)


def main():
    src = S3.ladder.load_sources()
    S = {n: dict(df=df, x=x, tr_all=tr, dv=dv, mid=None) for n, (df, x, tr, dv) in src.items()}
    lfw = {}
    for name in ("agedb_30", "calfw"):
        z = np.load(data.lfw_path(name)); lfw[name] = dict(x=z["x"], lab=z["lab"], mid=None)
    sets = {}
    for name, v in S.items():
        f = f"{E}/{name}_devpairs.csv"
        if not os.path.exists(f):
            data.dev_pairs(v["df"], v["dv"]).to_csv(f, index=False)
        sets[name] = (pd.read_csv(f), v["dv"], v["df"])
    rows = []
    r = S3.evaluate(S, sets, lfw, {k: v["x"] for k, v in S.items()}, {k: v["x"] for k, v in lfw.items()})
    r.update(protocol_T(S, "plain"))
    rows.append(dict(config="frozen", family="baseline", seed=-1, **r)); flush(rows, "frozen", r)
    path_N(S, lfw, sets, rows)
    path_Q(S, lfw, sets, rows)
    path_T(S, rows)
    df = pd.DataFrame(rows)
    met = [c for c in df.columns if c not in ("config", "family", "seed", "train_sec") and df[c].dtype != object]
    base = df[df.config == "frozen"][met].iloc[0]
    delta = (df.set_index("config")[met] - base).round(2)
    with open(f"{OUT}/{STAGE}_summary.md", "w") as fh:
        fh.write(f"# {STAGE}\n\nFrozen baseline:\n\n{base.round(2).to_frame().T.to_markdown(index=False)}\n\n")
        fh.write(f"Delta vs frozen (deterministic, one run each):\n\n{delta.T.to_markdown()}\n")


if __name__ == "__main__":
    main()
