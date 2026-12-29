"""Screen 3 (decided at the Screen 2 gate, 2026-11-04): four method paths on the frozen embedding.

A  training-free age erasure: LEACE (closed form) and INLP-style iterative nullspace projection, both
   estimated on within-identity-centred embeddings so that the removed subspace carries age, not identity.
B  age-gap score calibration: a ridge age estimator on the embedding, then a logistic score model on
   (cosine, estimated gap, estimated minimum age) fitted on training-identity pairs.
C  long-gap contrastive residual: x' = norm(x + B A x), B zero-initialised, InfoNCE with long-gap
   positives, relational distillation to the frozen similarity structure, early stopping on held-out
   training identities.
D  as C, with frozen intermediate features of the same backbone as extra module input
   (requires /work/emb/<ds>_mid.npz from pilot/mid_embed.py; skipped otherwise).

Training data: CACD-train and B3FD-train identities whose age span is >= 10 years (decided at the gate).
Evaluation: development data only. In addition to the Screen 2 metrics, a hard all-pairs protocol on the
CACD-dev and B3FD-dev identities: every genuine pair, impostors = all cross-identity pairs among up to
6,000 images (natural age-gap distribution, so a gap cue cannot be exploited), TAR at FAR 1e-4 / 1e-5,
and genuine subsets gap >= 20 and minimum age < 13.

usage: python pilot/screen3.py <paths: any of A,B,C,D> <seeds>
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aifr import data, metrics  # noqa: E402
import ladder  # noqa: E402

OUT = os.environ.get("OUT", "/tmp")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
E = data.E


# ----------------------------------------------------------------------------------------------- data
def id_span(df, mask):
    s = df[mask].groupby("name").age.agg(lambda a: a.max() - a.min())
    return set(s.index[s >= 10])


def load_all(with_mid=False):
    src = ladder.load_sources()
    out = {}
    for name, (df, x, tr, dv) in src.items():
        tr = tr & df.name.isin(id_span(df, tr)).values
        mid = None
        if with_mid:
            z = np.load(f"{E}/{name}_mid.npz"); mid = z["mid"].astype(np.float32)
            xe = z["emb"].astype(np.float32); nr = np.linalg.norm(xe, axis=1, keepdims=True)
            ok = nr[:, 0] > 0  # rows not re-extracted (unused B3FD rows) keep the cached embedding
            x = x.copy(); x[ok] = xe[ok] / nr[ok]
        out[name] = dict(df=df, x=x, tr=tr, dv=dv, mid=mid)
    lfw = {}
    for name in ("agedb_30", "calfw"):
        if with_mid:
            z = np.load(f"{E}/lfwfam_{name}_mid.npz"); x = z["emb"].astype(np.float32)
            x /= np.linalg.norm(x, axis=1, keepdims=True); lfw[name] = dict(x=x, lab=z["lab"], mid=z["mid"].astype(np.float32))
        else:
            z = np.load(data.lfw_path(name)); lfw[name] = dict(x=z["x"], lab=z["lab"], mid=None)
    return out, lfw


def train_arrays(S, key="x"):
    X = np.concatenate([S[s][key][S[s]["tr"]] for s in S])
    ids = np.concatenate([np.array([f"{s}:{n}" for n in S[s]["df"].name.values[S[s]["tr"]]], dtype=object) for s in S])
    ages = np.concatenate([S[s]["df"].age.values[S[s]["tr"]] for s in S]).astype(np.float32)
    return X, ids, ages


# ------------------------------------------------------------------------------------------ scoring
class Calib:
    """s' = w . [s, g, s*g, c, s*c] + b, g = |a_hat - b_hat| / 10, c = sigmoid((15 - min age_hat) / 3)."""

    def __init__(self, w, b):
        self.w = torch.tensor(w, dtype=torch.float32, device=DEV); self.b = float(b)

    @staticmethod
    def feats(s, aa, ab):
        g = (aa - ab).abs() / 10.0; c = torch.sigmoid((15 - torch.minimum(aa, ab)) / 3)
        return torch.stack([s, g, s * g, c, s * c], -1)

    def __call__(self, xa, xb, aa, ab):  # all-against-all score matrix
        s = xa @ xb.T
        return self.feats(s, aa[:, None].expand_as(s), ab[None, :].expand_as(s)) @ self.w + self.b

    def paired(self, xa, xb, aa, ab):
        s = (xa * xb).sum(-1); return self.feats(s, aa, ab) @ self.w + self.b


def pair_scores(x, a, A, B, scorer):
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(DEV)
    if scorer is None:
        return (xt[A] * xt[B]).sum(-1).cpu().numpy()
    at = torch.from_numpy(a.astype(np.float32)).to(DEV)
    return scorer.paired(xt[A], xt[B], at[A], at[B]).cpu().numpy()


def hard_allpairs(x, ids, ages, a_hat, scorer, prefix, n_imp=6000, seed=0):
    """Genuine: all same-identity pairs. Impostor: all cross-identity pairs among <= n_imp images."""
    rng = np.random.default_rng(seed)
    _, idn = np.unique(np.asarray(ids, dtype=object), return_inverse=True)
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(DEV)
    at = torch.from_numpy(a_hat.astype(np.float32)).to(DEV)
    # impostors
    sel = np.sort(rng.choice(len(x), size=min(n_imp, len(x)), replace=False))
    st = torch.from_numpy(sel).to(DEV); It = torch.from_numpy(idn).to(DEV)
    S = (xt[st] @ xt[st].T) if scorer is None else scorer(xt[st], xt[st], at[st], at[st])
    diff = It[st][:, None] != It[st][None, :]
    tri = torch.triu(torch.ones(len(st), len(st), dtype=torch.bool, device=DEV), 1)
    neg = S[diff & tri].float().cpu().numpy()
    # genuines
    order = np.argsort(idn, kind="stable"); cuts = np.flatnonzero(np.diff(idn[order])) + 1
    A, B = [], []
    for g in np.split(order, cuts):
        if len(g) > 1:
            i, j = np.triu_indices(len(g), 1); A.append(g[i]); B.append(g[j])
    A = np.concatenate(A); B = np.concatenate(B)
    pos = pair_scores(x, a_hat, torch.from_numpy(A).to(DEV), torch.from_numpy(B).to(DEV), scorer)
    gap = np.abs(ages[A] - ages[B]); mn = np.minimum(ages[A], ages[B])
    negs = np.sort(neg)[::-1]
    r = {}
    for far, tag in ((1e-4, "1e-4"), (1e-5, "1e-5")):
        k = int(np.floor(far * len(negs))); tau = np.nextafter(negs[k], np.inf)
        r[f"{prefix}hard_tar{tag}"] = 100 * float((pos >= tau).mean())
        for m, sub in (((gap >= 20), "gap>=20"), ((mn < 13), "child")):
            if m.sum() >= 30:
                r[f"{prefix}hard_tar{tag}[{sub}]"] = 100 * float((pos[m] >= tau).mean())
    r[f"{prefix}hard_n_imp"] = len(negs); r[f"{prefix}hard_n_gen"] = len(pos)
    r[f"{prefix}hard_n_gen[gap>=20]"] = int((gap >= 20).sum()); r[f"{prefix}hard_n_gen[child]"] = int((mn < 13).sum())
    return r


def rank1(x, ids, ages, a_hat, scorer, min_gap):
    if scorer is None:
        return data.cross_age_rank1(x, ids, ages, min_gap)
    _, idn = np.unique(np.asarray(ids, dtype=object), return_inverse=True)
    X = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(DEV)
    I = torch.from_numpy(idn).to(DEV); A = torch.from_numpy(np.asarray(ages, dtype=np.float32)).to(DEV)
    Ah = torch.from_numpy(a_hat.astype(np.float32)).to(DEV)
    hit = np.zeros(len(x), bool); has = np.zeros(len(x), bool)
    for s0 in range(0, len(x), 2048):
        r = torch.arange(s0, min(s0 + 2048, len(x)), device=DEV)
        S = scorer(X[r], X, Ah[r], Ah)
        same = I[r][:, None] == I[None, :]; near = (A[r][:, None] - A[None, :]).abs() < min_gap
        S[torch.arange(len(r), device=DEV), r] = -float("inf"); S[same & near] = -float("inf")
        same[torch.arange(len(r), device=DEV), r] = False
        has[r.cpu().numpy()] = (same & ~near).any(1).cpu().numpy()
        hit[r.cpu().numpy()] = (I[S.argmax(1)] == I[r]).cpu().numpy()
    return float(hit[has].mean()), int(has.sum())


def evaluate(S, sets, lfw, xs, lx, a_hat=None, la_hat=None, scorer=None):
    r = {}
    for name, (P, mask, df) in sets.items():
        x = xs[name]; ah = a_hat[name] if a_hat else df.age.values.astype(np.float32)
        s = pair_scores(x, ah, torch.from_numpy(P.a.values).to(DEV), torch.from_numpy(P.b.values).to(DEV), scorer)
        y = P.label.values
        r[f"{name}_acc"] = 100 * metrics.kfold_accuracy(s, y, P.fold.values)[0]
        r[f"{name}_tar@1e-3"] = 100 * metrics.tar_at_far(s, y, 1e-3)
        ids = df.name.values[mask]; ages = df.age.values[mask].astype(np.float32)
        for g in (0, 20):
            v, n = rank1(x[mask], ids, ages, ah[mask], scorer, g)
            if n >= 30:
                r[f"{name}_rank1_gap>={g}"] = 100 * v
        r.update(hard_allpairs(x[mask], ids, ages, ah[mask], scorer, f"{name}_"))
    for name, d in lfw.items():
        x = lx[name]; n = len(d["lab"]); ah = la_hat[name] if la_hat else np.zeros(2 * n, np.float32)
        idx = torch.arange(n, device=DEV)
        sc = pair_scores(x, ah, idx, idx + n, scorer)
        r[f"{name}_acc"] = 100 * metrics.kfold_accuracy(sc, d["lab"], np.arange(n) * 10 // n)[0]
        r[f"{name}_tar@1e-3"] = 100 * metrics.tar_at_far(sc, d["lab"], 1e-3)
    return r


# ------------------------------------------------------------------------------------------ path A
def id_centre(X, ids):
    _, inv = np.unique(ids, return_inverse=True)
    m = np.zeros((inv.max() + 1, X.shape[1]), np.float64); np.add.at(m, inv, X)
    m /= np.bincount(inv)[:, None]
    return X - m[inv]


def leace_fit(X, ids, Z, eps=1e-4):
    """LEACE (Belrose et al., 2023) on within-identity-centred data; returns an erasure function."""
    Xc = id_centre(X.astype(np.float64), ids); Zc = id_centre(Z.astype(np.float64), ids)
    n = len(X); Sig = Xc.T @ Xc / n + eps * np.eye(X.shape[1])
    ev, U = np.linalg.eigh(Sig)
    W = (U / np.sqrt(ev)) @ U.T; Wp = (U * np.sqrt(ev)) @ U.T
    C = Xc.T @ Zc / n
    Q, s, _ = np.linalg.svd(W @ C, full_matrices=False); Q = Q[:, s > 1e-8 * s.max()]
    M = Wp @ Q @ Q.T @ W; mu = X.mean(0)
    return lambda x, alpha=1.0: x - alpha * (x - mu) @ M.T


def inlp_fit(X, ids, ages, k, lam=1.0):
    """Iterative nullspace projection with ridge age regressors on within-identity-centred data."""
    Xc = id_centre(X.astype(np.float64), ids); y = ages - ages.mean()
    _, inv = np.unique(ids, return_inverse=True)
    m = np.bincount(inv, weights=ages) / np.bincount(inv); yc = ages - m[inv]
    P = np.eye(X.shape[1]); dirs = []
    for _ in range(k):
        Xp = Xc @ P
        w = np.linalg.solve(Xp.T @ Xp + lam * np.eye(X.shape[1]), Xp.T @ yc)
        w /= np.linalg.norm(w); dirs.append(w)
        Qm = np.linalg.qr(np.stack(dirs, 1))[0]; P = np.eye(X.shape[1]) - Qm @ Qm.T
    _ = y
    return lambda x, alpha=1.0: x - alpha * x @ (np.eye(X.shape[1]) - P)


def path_A(S, lfw, sets, rows):
    X, ids, ages = train_arrays(S)
    nrm = lambda v: (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)  # noqa: E731
    bins = np.digitize(ages, np.arange(10, 80, 10)); Z1 = ((ages - 40) / 15)[:, None]
    Zb = np.eye(bins.max() + 1)[bins]
    erasers = {"A_leace_age": leace_fit(X, ids, Z1), "A_leace_bins": leace_fit(X, ids, Zb)}
    for k in (1, 4, 16):
        erasers[f"A_inlp_k{k}"] = inlp_fit(X, ids, ages, k)
    for nm, f in erasers.items():
        for alpha in (0.5, 1.0):
            t = time.time()
            xs = {k: nrm(f(v["x"], alpha)) for k, v in S.items()}
            lx = {k: nrm(f(v["x"], alpha)) for k, v in lfw.items()}
            r = evaluate(S, sets, lfw, xs, lx)
            rows.append(dict(config=f"{nm}_a{alpha}", seed=0, deploy_params=512 * 512, train_sec=round(time.time() - t, 1), **r))
            flush(rows, f"{nm} a{alpha}", r)


# ------------------------------------------------------------------------------------------ path B
def age_regressor(X, ages, lam=10.0):
    Xa = np.c_[X, np.ones(len(X))]
    w = np.linalg.solve(Xa.T @ Xa + lam * np.eye(Xa.shape[1]), Xa.T @ ages)
    return lambda x: np.c_[x, np.ones(len(x))] @ w


def sample_pairs(ids, n_neg, rng):
    _, idn = np.unique(ids, return_inverse=True)
    order = np.argsort(idn, kind="stable"); cuts = np.flatnonzero(np.diff(idn[order])) + 1
    A, B = [], []
    for g in np.split(order, cuts):
        if len(g) > 1:
            i, j = np.triu_indices(len(g), 1)
            k = rng.choice(len(i), size=min(len(i), 40), replace=False); A.append(g[i[k]]); B.append(g[j[k]])
    A = np.concatenate(A); B = np.concatenate(B)
    na = rng.integers(len(ids), size=n_neg); nb = rng.integers(len(ids), size=n_neg)
    ok = idn[na] != idn[nb]
    return A, B, na[ok], nb[ok]


def fit_logistic(F_, y, wts, steps=500):
    Ft = torch.from_numpy(F_).float().to(DEV); yt = torch.from_numpy(y).float().to(DEV)
    wt = torch.from_numpy(wts).float().to(DEV)
    w = torch.zeros(F_.shape[1], device=DEV, requires_grad=True); b = torch.zeros(1, device=DEV, requires_grad=True)
    with torch.no_grad():
        w[0] = 10.0
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(); L = (wt * F.binary_cross_entropy_with_logits(Ft @ w + b, yt, reduction="none")).sum() / wt.sum() + 1e-4 * (w[1:] ** 2).sum()
        L.backward(); return L
    opt.step(closure)
    return w.detach().cpu().numpy(), float(b.item())


def path_B(S, lfw, sets, rows, seeds):
    X, ids, ages = train_arrays(S)
    reg = age_regressor(X, ages)
    mae = {k: float(np.abs(reg(v["x"][v["dv"]]) - v["df"].age.values[v["dv"]]).mean()) for k, v in S.items()}
    a_hat = {k: reg(v["x"]).astype(np.float32) for k, v in S.items()}
    la_hat = {k: reg(v["x"]).astype(np.float32) for k, v in lfw.items()}
    ah_tr = reg(X).astype(np.float32)
    for sd in range(seeds):
        rng = np.random.default_rng(sd)
        A, B, NA, NB = sample_pairs(ids, 2_000_000, rng)
        xt = torch.from_numpy(X).to(DEV); at = torch.from_numpy(ah_tr).to(DEV)
        def feats(a, b, c=100_000):
            return np.concatenate([Calib.feats((xt[a[i:i + c]] * xt[b[i:i + c]]).sum(-1), at[a[i:i + c]], at[b[i:i + c]]).cpu().numpy()
                                   for i in range(0, len(a), c)])
        ta, tb, tna, tnb = (torch.from_numpy(v).to(DEV) for v in (A, B, NA, NB))
        Fp, Fn = feats(ta, tb), feats(tna, tnb)
        for variant in ("random", "hardneg"):
            # negative weights: uniform ("random"), or half of the negative mass on the top 1 % impostor
            # scores, the low-FAR region ("hardneg"); positives and negatives carry equal total weight
            wn = np.full(len(Fn), 1.0 / len(Fn))
            if variant == "hardneg":
                top = Fn[:, 0] >= np.quantile(Fn[:, 0], 0.99)
                wn = np.where(top, 0.5 / top.sum(), 0.5 / (~top).sum())
            F_ = np.concatenate([Fp, Fn]); y = np.r_[np.ones(len(Fp)), np.zeros(len(Fn))]
            wts = np.r_[np.full(len(Fp), 0.5 / len(Fp)), 0.5 * wn]
            w, b = fit_logistic(F_, y, wts)
            cal = Calib(w, b); t = time.time()
            xs = {k: v["x"] for k, v in S.items()}; lx = {k: v["x"] for k, v in lfw.items()}
            r = evaluate(S, sets, lfw, xs, lx, a_hat, la_hat, cal)
            r.update({f"{k}_age_mae": v for k, v in mae.items()})
            rows.append(dict(config=f"B_calib_{variant}", seed=sd, deploy_params=513 + 6, train_sec=round(time.time() - t, 1),
                             coef=json.dumps([round(float(c), 4) for c in w] + [round(b, 4)]), **r))
            flush(rows, f"B {variant} {sd}", r)


# ------------------------------------------------------------------------------------------ path C/D
class Residual(nn.Module):
    def __init__(self, d, r, d_mid=0, hidden=0):
        super().__init__()
        self.d_mid = d_mid
        if d_mid:
            self.A = nn.Sequential(nn.LayerNorm(d + d_mid), nn.Linear(d + d_mid, hidden), nn.GELU(), nn.Linear(hidden, r, bias=False))
        else:
            self.A = nn.Linear(d, r, bias=False)
        self.B = nn.Linear(r, d, bias=False); nn.init.zeros_(self.B.weight)

    def forward(self, x, mid=None):
        h = self.A(torch.cat([x, mid], 1) if self.d_mid else x)
        return F.normalize(x + self.B(h), dim=1)


def fit_residual(cfg, X, M, ids, ages, seed):
    """InfoNCE with long-gap positives + relational distillation; early stop on held-out training ids."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    names = np.unique(ids); val_names = set(rng.choice(names, size=len(names) // 10, replace=False))
    is_val = np.isin(ids, list(val_names))
    _, idn = np.unique(ids, return_inverse=True)
    Xg = torch.from_numpy(X).to(DEV); Mg = torch.from_numpy(M).to(DEV) if M is not None else None
    tr_groups = [g for g in np.split(np.argsort(idn, kind="stable"), np.flatnonzero(np.diff(np.sort(idn))) + 1) if not is_val[g[0]]]
    mod = Residual(X.shape[1], cfg["rank"], 0 if M is None else M.shape[1], cfg.get("hidden", 256)).to(DEV)
    opt = torch.optim.AdamW(mod.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    Pn, tau, lam = cfg.get("P", 256), cfg.get("tau", 0.05), cfg["w_distill"]
    v_idx = np.where(is_val)[0]
    best, best_state, bad, hist = -1, None, 0, []
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        mod.train()
        order = np.concatenate([rng.permutation(len(tr_groups)) for _ in range(cfg.get("reps", 20))])
        for s in range(0, len(order) - Pn + 1, Pn):
            a_i, p_i = [], []
            for u in order[s:s + Pn]:
                g = tr_groups[u]; i = rng.choice(g); gap = np.abs(ages[g] - ages[i])
                cand = g[gap >= cfg.get("min_gap", 10)]
                if len(cand) == 0:
                    cand = g[g != i] if len(g) > 1 else g
                a_i.append(i); p_i.append(rng.choice(cand))
            a_t = torch.from_numpy(np.array(a_i)).to(DEV); p_t = torch.from_numpy(np.array(p_i)).to(DEV)
            za, zp = Xg[a_t], Xg[p_t]
            ea = mod(za, Mg[a_t] if Mg is not None else None); ep_ = mod(zp, Mg[p_t] if Mg is not None else None)
            logits = ea @ ep_.T / tau; lab = torch.arange(len(a_t), device=DEV)
            L_nce = 0.5 * (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab))
            E2 = torch.cat([ea, ep_]); Z2 = torch.cat([za, zp])
            L_rel = F.kl_div(F.log_softmax(E2 @ E2.T / tau, 1), F.softmax(Z2 @ Z2.T / tau, 1), reduction="batchmean")
            loss = L_nce + lam * L_rel
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        # validation: TAR@1e-4 on all pairs of held-out training identities (genuines with gap >= 10 weighted equally)
        mod.eval()
        with torch.no_grad():
            ev = torch.cat([mod(Xg[torch.from_numpy(v_idx[i:i + 65536]).to(DEV)],
                                Mg[torch.from_numpy(v_idx[i:i + 65536]).to(DEV)] if Mg is not None else None)
                            for i in range(0, len(v_idx), 65536)]).cpu().numpy()
        vr = hard_allpairs(ev, ids[v_idx], ages[v_idx], ages[v_idx], None, "", n_imp=4000, seed=0)
        score = vr["hard_tar1e-4"] + vr.get("hard_tar1e-4[gap>=20]", 0)
        hist.append(dict(ep=ep, nce=round(float(L_nce.detach()), 4), rel=round(float(L_rel.detach()), 4), val=round(score, 3)))
        if ep == 0:
            # frozen reference on the same validation identities
            with torch.no_grad():
                fr = hard_allpairs(X[v_idx], ids[v_idx], ages[v_idx], ages[v_idx], None, "", n_imp=4000, seed=0)
            hist[-1]["val_frozen"] = round(fr["hard_tar1e-4"] + fr.get("hard_tar1e-4[gap>=20]", 0), 3)
        if score > best:
            best, bad = score, 0; best_state = {k: v.detach().clone() for k, v in mod.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.get("patience", 3):
                break
    mod.load_state_dict(best_state); mod.eval()
    n_par = sum(p.numel() for p in mod.parameters())
    return mod, dict(cfg=cfg, deploy_params=n_par, train_sec=round(time.time() - t0, 1), hist=hist, best_val=best)


@torch.no_grad()
def apply_res(mod, X, M=None):
    out = []
    for i in range(0, len(X), 65536):
        x = torch.from_numpy(np.ascontiguousarray(X[i:i + 65536], dtype=np.float32)).to(DEV)
        m = torch.from_numpy(np.ascontiguousarray(M[i:i + 65536], dtype=np.float32)).to(DEV) if M is not None else None
        out.append(mod(x, m).cpu().numpy())
    return np.concatenate(out)


EP = int(os.environ.get("EP", 30))
C_CFGS = {
    "C_r16_d1": dict(rank=16, w_distill=1.0, lr=1e-3, epochs=EP),
    "C_r16_d10": dict(rank=16, w_distill=10.0, lr=1e-3, epochs=EP),
    "C_r64_d1": dict(rank=64, w_distill=1.0, lr=1e-3, epochs=EP),
    "C_r64_d10": dict(rank=64, w_distill=10.0, lr=1e-3, epochs=EP),
    "C_r64_d1_gap20": dict(rank=64, w_distill=1.0, lr=1e-3, epochs=EP, min_gap=20),
}
D_CFGS = {
    "D_r64_d1": dict(rank=64, w_distill=1.0, lr=1e-3, epochs=EP, hidden=128),
    "D_r64_d10": dict(rank=64, w_distill=10.0, lr=1e-3, epochs=EP, hidden=128),
    "D_r16_d1": dict(rank=16, w_distill=1.0, lr=1e-3, epochs=EP, hidden=128),
}


def path_CD(S, lfw, sets, rows, seeds, cfgs, use_mid, info):
    X, ids, ages = train_arrays(S)
    M = train_arrays(S, "mid")[0] if use_mid else None
    for cname, cfg in cfgs.items():
        for sd in range(seeds):
            mod, inf = fit_residual(cfg, X, M, ids, ages, sd)
            xs = {k: apply_res(mod, v["x"], v["mid"] if use_mid else None) for k, v in S.items()}
            lx = {k: apply_res(mod, v["x"], v["mid"] if use_mid else None) for k, v in lfw.items()}
            r = evaluate(S, sets, lfw, xs, lx)
            rows.append(dict(config=cname, seed=sd, deploy_params=inf["deploy_params"], train_sec=inf["train_sec"], **r))
            info[f"{cname}/{sd}"] = inf
            json.dump(info, open(f"{OUT}/{STAGE}_info.json", "w"), indent=1, default=str)
            flush(rows, f"{cname} {sd}", r)


# ------------------------------------------------------------------------------------------ driver
STAGE = "screen3"


def flush(rows, tag, r):
    pd.DataFrame(rows).to_csv(f"{OUT}/{STAGE}.csv", index=False)
    print(tag, {k: round(v, 2) for k, v in r.items() if isinstance(v, float)}, flush=True)


def summarise(rows):
    df = pd.DataFrame(rows)
    met = [c for c in df.columns if c not in ("config", "seed", "deploy_params", "train_sec", "coef") and df[c].dtype != object]
    base = df[df.config == "frozen"][met].iloc[0]
    g = df[df.config != "frozen"].groupby("config", sort=False)[met]
    delta = (g.mean() - base).round(2); sd_ = g.std().round(2)
    with open(f"{OUT}/{STAGE}_summary.md", "w") as fh:
        fh.write(f"# {STAGE}\n\nFrozen baseline:\n\n{base.round(2).to_frame().T.to_markdown(index=False)}\n\n")
        fh.write(f"Mean minus frozen:\n\n{delta.T.to_markdown()}\n\nSD across seeds:\n\n{sd_.T.to_markdown()}\n")


def main(paths, seeds):
    global STAGE
    use_mid = "D" in paths
    STAGE = "screen3d" if use_mid else "screen3"
    S, lfw = load_all(with_mid=use_mid)
    sets = {}
    for name, v in S.items():
        f = f"{E}/{name}_devpairs.csv"
        if not os.path.exists(f):
            data.dev_pairs(v["df"], v["dv"]).to_csv(f, index=False)
        sets[name] = (pd.read_csv(f), v["dv"], v["df"])
    meta = {k: dict(train_imgs=int(v["tr"].sum()), train_ids=int(v["df"].name[v["tr"]].nunique())) for k, v in S.items()}
    json.dump(meta, open(f"{OUT}/{STAGE}_meta.json", "w"), indent=1)
    rows = []
    r = evaluate(S, sets, lfw, {k: v["x"] for k, v in S.items()}, {k: v["x"] for k, v in lfw.items()})
    rows.append(dict(config="frozen", seed=-1, **r)); flush(rows, "frozen", r)
    info = {}
    if "A" in paths:
        path_A(S, lfw, sets, rows)
    if "B" in paths:
        path_B(S, lfw, sets, rows, seeds)
    if "C" in paths:
        path_CD(S, lfw, sets, rows, seeds, C_CFGS, False, info)
    if "D" in paths:  # C rerun on the re-extracted embedding is the matched control for D
        path_CD(S, lfw, sets, rows, seeds, {"C_r64_d1": C_CFGS["C_r64_d1"]}, False, info)
        path_CD(S, lfw, sets, rows, seeds, D_CFGS, True, info)
    summarise(rows)


if __name__ == "__main__":
    main(sys.argv[1].split(","), int(sys.argv[2]))
