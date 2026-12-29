"""Round 3, direction A (development only): training-free re-ranking on frozen embeddings, beyond DBA.

All methods are transductive over the unlabelled scored pool, as DBA (Study 1); no labels or ages enter any method.
Methods (refined embeddings or a refined similarity matrix):
  frozen; dba k (Study 1, k 3/5/10); dba2 (DBA applied twice); mdba (DBA over mutual neighbours only);
  aqe (alpha-query expansion, Radenovic et al. 2019, alpha 3, k 5/10); diff (graph diffusion, Iscen et al. 2017:
  kNN graph with s^3 weights, symmetric normalisation, F = (I - a S)^-1, a 0.9/0.99, k 10/30);
  krr (k-reciprocal re-ranking, Zhong et al. 2017: k1 20, k2 6, lambda 0.3); dba+diff, dba+krr.
Pools (development): b3fd_dev, cacd_dev (Study 1 dev splits) and agedb_dev (round 2b split).
Primary: rank-1 across an age gap >= 20 (Study 1 protocol: same-identity images within 20 years removed from the
gallery); secondary child->adult rank-1 on agedb_dev.
Selection and GATE (pre-registered, docs/DECISIONS.md "Round 3"): one method chosen by the mean over both backbones of
B3FD-dev rank-1 gap>=20; it passes if it beats frozen+DBA (k 5) by >= 2.0 points there on both backbones and does not
lose on cacd_dev or agedb_dev.
usage: python src/rerank.py   (writes $OUT/rerank.csv, $OUT/rerank_gate.txt)
"""
import json, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
import common as K, evaluate as EV  # noqa: E402

OUT = os.environ.get("OUT", "/tmp"); DEV = "cuda" if torch.cuda.is_available() else "cpu"
T = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(DEV)  # noqa: E731


def knn(S, k):
    S = S.clone(); S.fill_diagonal_(-2); return S.topk(min(k, len(S) - 1), dim=1)


def dba(x, k=5, mutual=False):
    X = T(x); S = X @ X.T; v, i = knn(S, k)
    w = v.clamp(min=0) ** 3
    if mutual:
        M = torch.zeros_like(S, dtype=torch.bool); M.scatter_(1, i, True)
        w = w * M.T.gather(1, i).float()  # keep j in N(i) only if i in N(j)
    y = X + (w[..., None] * X[i]).sum(1)
    return torch.nn.functional.normalize(y, dim=1).cpu().numpy()


def aqe(x, k=5, alpha=3.0):
    X = T(x); S = X @ X.T; v, i = knn(S, k)
    y = X + ((v.clamp(min=0) ** alpha)[..., None] * X[i]).sum(1)
    return torch.nn.functional.normalize(y, dim=1).cpu().numpy()


def diffusion(x, k=10, a=0.9):
    X = T(x); n = len(X); S = X @ X.T; v, i = knn(S, k)
    W = torch.zeros_like(S); W.scatter_(1, i, v.clamp(min=0) ** 3); W = torch.minimum(W, W.T)  # mutual kNN graph
    d = W.sum(1).clamp(min=1e-8) ** -0.5; Sn = d[:, None] * W * d[None, :]
    F = torch.linalg.inv(torch.eye(n, device=DEV) - a * Sn)
    F = F / F.diagonal().clamp(min=1e-8).sqrt()[:, None] / F.diagonal().clamp(min=1e-8).sqrt()[None, :]
    return F + 1e-3 * S  # cosine as tie-breaker among unreachable nodes


def krr(x, k1=20, k2=6, lam=0.3):
    """k-reciprocal re-ranking (Zhong et al. 2017), all images as probe and gallery; returns a similarity (-distance)."""
    X = T(x); n = len(X); S = X @ X.T; Dm = (2 - 2 * S).clamp(min=0)
    rank = Dm.argsort(1)[:, :k1 + 1].cpu().numpy(); R = [set(r) for r in rank]
    rank2 = Dm.argsort(1)[:, :int(round(k1 / 2)) + 1].cpu().numpy()
    V = np.zeros((n, n), np.float32); Dn = Dm.cpu().numpy()
    for p in range(n):
        rec = [j for j in rank[p] if p in R[j]]; exp = list(rec)
        for c in rec:
            rc = [j for j in rank2[c] if c in set(rank2[j])]
            if len(set(rc) & set(rec)) > 2 / 3 * len(rc):
                exp += rc
        exp = np.unique(exp); w = np.exp(-Dn[p, exp]); V[p, exp] = w / w.sum()
    if k2 > 1:
        V = V[rank[:, :k2]].mean(1)
    Vt = T(V); mn = torch.zeros(n, n, device=DEV)
    for p in range(n):  # sparse Jaccard: only the support of V[p] contributes to sum_j min(V[p,j], V[q,j])
        nz = Vt[p].nonzero().squeeze(1); mn[p] = torch.minimum(Vt[p, nz][None, :], Vt[:, nz]).sum(1)
    jac = 1 - mn / (2 - mn)
    return -((1 - lam) * jac + lam * Dm)


def rank1_sim(S, ids, ages, gap=20):
    """cross_age_rank1 of the Study 1 harness, on a given similarity matrix."""
    _, idn = np.unique(np.asarray(ids, dtype=object), return_inverse=True); I = torch.from_numpy(idn).to(DEV)
    A = torch.from_numpy(np.asarray(ages, dtype=np.float32)).to(DEV); S = S.clone().float()
    same = I[:, None] == I[None, :]; near = (A[:, None] - A[None, :]).abs() < gap
    S.fill_diagonal_(-float("inf")); S[same & near] = -float("inf"); same.fill_diagonal_(False)
    mate = (same & ~near).any(1); hit = I[S.argmax(1)] == I
    return 100 * float(hit[mate].float().mean()), int(mate.sum())


def c2a_sim(S, young, ids):
    _, idn = np.unique(np.asarray(ids, dtype=object), return_inverse=True); Y, A = np.where(young)[0], np.where(~young)[0]
    sub = S[torch.from_numpy(Y).to(DEV)][:, torch.from_numpy(A).to(DEV)]
    return 100 * float((idn[A][sub.argmax(1).cpu().numpy()] == idn[Y]).mean())


def pools(bb):
    out = {}
    b = pd.read_csv(f"{K.E}/b3fd.csv"); _, dv = K.b3fd_masks(b); o, f = K.cached("b3fd", bb)
    out["b3fd_dev"] = (K.nrm(o[dv] + f[dv]), b.name.values[dv], b.age.values[dv].astype(np.float32))
    c = pd.read_csv(f"{K.E}/cacd.csv"); cm = K.cacd_dev_mask(c); o, f = K.cached("cacd", bb)
    out["cacd_dev"] = (K.nrm(o[cm] + f[cm]), c.name.values[cm], c.age.values[cm].astype(np.float32))
    if os.path.exists(f"{K.E}/agedb.csv"):
        a = pd.read_csv(f"{K.E}/agedb.csv"); am = (a.split.values == "dev"); z = np.load(f"{K.E}/agedb{K.suffix(bb)}.npz")
        out["agedb_dev"] = (K.nrm(z["orig"][am].astype(np.float32) + z["flip"][am].astype(np.float32)), a.name.values[am], a.age.values[am].astype(np.float32))
    return out


METHODS = {"frozen": lambda x: x, "dba3": lambda x: dba(x, 3), "dba5": lambda x: dba(x, 5), "dba10": lambda x: dba(x, 10),
           "dba2": lambda x: dba(dba(x, 5), 5), "mdba5": lambda x: dba(x, 5, True), "mdba10": lambda x: dba(x, 10, True),
           "aqe5": lambda x: aqe(x, 5), "aqe10": lambda x: aqe(x, 10),
           "diff10_.9": lambda x: diffusion(x, 10, .9), "diff30_.9": lambda x: diffusion(x, 30, .9), "diff10_.99": lambda x: diffusion(x, 10, .99),
           "krr": lambda x: krr(x), "dba5+diff10": lambda x: diffusion(dba(x, 5), 10, .9), "dba5+krr": lambda x: krr(dba(x, 5))}
rows = []
for bb in ("ir50", "ir101"):
    for pool, (x, ids, ages) in pools(bb).items():
        for name, fn in METHODS.items():
            if name.startswith(("krr", "dba5+krr")) and len(x) > 12000:
                continue
            t = time.time(); r = fn(x); S = r if torch.is_tensor(r) else T(r) @ T(r).T
            v, n = rank1_sim(S, ids, ages, 20); row = dict(bb=bb, pool=pool, method=name, rank1_gap20=v, n=n, n_img=len(x), sec=round(time.time() - t, 1))
            if pool == "agedb_dev":
                keep = (ages < 18) | (ages >= 25); kk = torch.from_numpy(np.where(keep)[0]).to(DEV)
                row["c2a_rank1"] = c2a_sim(S[kk][:, kk], ages[keep] < 18, ids[keep])
            rows.append(row); print(json.dumps(row), flush=True); del S
        pd.DataFrame(rows).to_csv(f"{OUT}/rerank.csv", index=False)
D = pd.DataFrame(rows); P = D.pivot_table(index="method", columns=["bb", "pool"], values="rank1_gap20")
sel = P[[("ir50", "b3fd_dev"), ("ir101", "b3fd_dev")]].mean(1).drop(["frozen", "dba5"]).idxmax()
lines = [P.round(2).to_string(), f"selected (mean B3FD-dev over backbones): {sel}"]
ok = True
for bb in ("ir50", "ir101"):
    d = P.loc[sel, (bb, "b3fd_dev")] - P.loc["dba5", (bb, "b3fd_dev")]; ok &= d >= 2.0
    others = {p: round(P.loc[sel, (bb, p)] - P.loc["dba5", (bb, p)], 2) for p in ("cacd_dev", "agedb_dev") if (bb, p) in P.columns}
    ok &= all(v >= 0 for v in others.values()); lines.append(f"{bb}: {sel} - dba5 on b3fd_dev = {d:+.2f}; others {others}")
lines.append(f"GATE {'PASS' if ok else 'FAIL'}")
open(f"{OUT}/rerank_gate.txt", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
