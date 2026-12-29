"""Single test evaluation of the frozen Study 1 design (docs/DECISIONS.md, 2026-11-06).

Backbones: arcface_ir101, adaface_ir101_wf12m, adaface_ir50_casia, adaface_ir18_casia.
Methods: frozen; DBA k=5 (pool = the test corpus itself, unlabelled); LEACE 10-year bins, alpha 1, six fits on
80 % identity subsets of CACD-train + B3FD-train (span >= 5 y), CACD-VS fold-wise identity exclusion; LEACE + DBA.
Endpoints and inference as frozen in docs/DECISIONS.md (paired bootstrap, 2,000 replicates, Holm per method).

usage: python pilot/final_test.py [B]
outputs: final_test.json (all values, per-fit LEACE values, bootstrap summaries), final_test_rows.csv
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
import screen4a as S4  # noqa: E402
import screen5 as S5  # noqa: E402
from aifr import data, metrics  # noqa: E402

OUT = os.environ.get("OUT", "/tmp"); E = data.E; DEV = S3.DEV
BBS = ["arcface_ir101", "adaface_ir101_wf12m", "adaface_ir50_casia", "adaface_ir18_casia"]
PRIMARY = ["fgnet_rank1", "fgnet_rank1_gap>=20", "cacdvs_ap_tar1e-3"]
NONINF = "cacdvs_acc"
K = 5; SEEDS = range(100, 106)
nrm = S5.nrm


def load_test(bb):
    os.environ["AIFR_BB"] = "" if bb == "arcface_ir101" else bb
    out = {}
    for ds in ("cacdvs", "fgnet"):
        z = np.load(f"{E}/{ds}{data.bb_suffix()}.npz"); out[ds] = nrm(z["orig"].astype(np.float32) + z["flip"].astype(np.float32))
    os.environ["AIFR_BB"] = ""
    return out


# ------------------------------------------------------------------------------------------- metrics
class Endpoints:
    def __init__(self, vs, fg, B):
        a = vs[vs.side == 0].sort_values("pair"); b = vs[vs.side == 1].sort_values("pair")
        self.ia, self.ib = a.index.values, b.index.values
        self.y = a.label.values; self.fold = a.fold.values
        # all-pairs on CACD-VS: identities from the CACD match (cosine > 0.95); unmatched images act as impostors only
        ok = vs.match_cos.values > 0.95
        lab = np.where(ok, vs.name.astype(str).values, np.array([f"_u{i}" for i in range(len(vs))], dtype=object))
        _, self.vs_id = np.unique(lab, return_inverse=True)
        self.vs_age = np.where(ok, vs.age.values, -1).astype(float)
        self.fg_id = fg.subject.values; self.fg_age = fg.age.values
        rng = np.random.default_rng(7)
        u_fg = np.unique(self.fg_id); u_vs = np.unique(self.vs_id)
        self.rep_fg = np.vstack([np.ones(len(u_fg))] + [np.bincount(rng.integers(0, len(u_fg), len(u_fg)), minlength=len(u_fg)) for _ in range(B)])
        self.rep_vs = np.vstack([np.ones(len(u_vs))] + [np.bincount(rng.integers(0, len(u_vs), len(u_vs)), minlength=len(u_vs)) for _ in range(B)])
        self.rep_pair = np.vstack([np.arange(len(self.y))] + [rng.integers(0, len(self.y), len(self.y)) for _ in range(B)])
        self.fg_inv = np.searchsorted(u_fg, self.fg_id)

    # point values ------------------------------------------------------------------------------
    def point(self, xv, xf):
        r = {}
        s = np.sum(xv[self.ia] * xv[self.ib], 1)
        acc, accs, correct = metrics.kfold_accuracy(s, self.y, self.fold)
        r["cacdvs_acc"] = 100 * acc; r["cacdvs_acc_fold_sd"] = 100 * accs.std()
        for far in (1e-2, 1e-3):
            r[f"cacdvs_tar@{far:g}"] = 100 * metrics.tar_at_far(s, self.y, far)
        r.update(self.allpairs(xv, self.vs_id, "cacdvs_ap")); r.update(self.allpairs(xf, self.fg_id, "fgnet_ap"))
        r1, hit = metrics.rank1_loo(xf, self.fg_id); r["fgnet_rank1"] = 100 * r1
        for lo, hi, nm in ((0, 13, "child"), (13, 200, "adult")):
            m = (self.fg_age >= lo) & (self.fg_age < hi); r[f"fgnet_rank1_{nm}_probe"] = 100 * float(hit[m].mean())
        for g in (10, 20):
            v, n = data.cross_age_rank1(xf, self.fg_id, self.fg_age, g); r[f"fgnet_rank1_gap>={g}"] = 100 * v; r[f"fgnet_rank1_gap>={g}_n"] = n
        return r, correct

    @staticmethod
    def allpairs(x, ids, tag):
        X = torch.from_numpy(x).to(DEV); I = torch.from_numpy(np.asarray(ids)).to(DEV)
        S = X @ X.T; tri = torch.triu(torch.ones_like(S, dtype=torch.bool), 1)
        same = I[:, None] == I[None, :]
        pos = S[tri & same].cpu().numpy(); neg = np.sort(S[tri & ~same].cpu().numpy())[::-1]
        r = {f"{tag}_n_gen": len(pos), f"{tag}_n_imp": len(neg)}
        for far in (1e-3, 1e-4):
            tau = np.nextafter(neg[int(far * len(neg))], np.inf); r[f"{tag}_tar{far:.0e}".replace("e-0", "e-")] = 100 * float((pos >= tau).mean())
        return r

    # bootstrap replicates -----------------------------------------------------------------------
    def boot(self, xv, xf):
        out = {}
        # FG-NET rank-1 (all probes, and gap >= 20): identity-level weights on probes
        _, hit = metrics.rank1_loo(xf, self.fg_id)
        w = self.rep_fg[:, self.fg_inv]
        out["fgnet_rank1"] = 100 * (w * hit).sum(1) / w.sum(1)
        hit20, has20 = cross_hits(xf, self.fg_id, self.fg_age, 20)
        w20 = w * has20; out["fgnet_rank1_gap>=20"] = 100 * (w20 * hit20).sum(1) / w20.sum(1)
        # CACD-VS all-pairs TAR at FAR 1e-3, identity-level weights (pair weight w_i w_j / w_i for genuines)
        out["cacdvs_ap_tar1e-3"] = weighted_allpairs(xv, self.vs_id, self.rep_vs, 1e-3)
        # CACD-VS accuracy, pair-level resampling of per-pair correctness at the protocol thresholds
        s = np.sum(xv[self.ia] * xv[self.ib], 1)
        correct = metrics.kfold_accuracy(s, self.y, self.fold)[2].astype(float)
        out["cacdvs_acc"] = 100 * correct[self.rep_pair].mean(1)
        return out


def cross_hits(x, ids, ages, g):
    X = torch.from_numpy(x).to(DEV); _, idn = np.unique(ids, return_inverse=True)
    I = torch.from_numpy(idn).to(DEV); A = torch.from_numpy(np.asarray(ages, np.float32)).to(DEV)
    S = X @ X.T; same = I[:, None] == I[None, :]; near = (A[:, None] - A[None, :]).abs() < g
    S.fill_diagonal_(-float("inf")); S[same & near] = -float("inf")
    eye = torch.eye(len(x), dtype=torch.bool, device=DEV)
    has = (same & ~near & ~eye).any(1).cpu().numpy()
    hit = (I[S.argmax(1)] == I).cpu().numpy()
    return hit & has, has.astype(float)


def weighted_allpairs(x, ids, W, far):
    X = torch.from_numpy(x).to(DEV); I = torch.from_numpy(np.asarray(ids)).to(DEV)
    S = X @ X.T; tri = torch.triu(torch.ones_like(S, dtype=torch.bool), 1); same = I[:, None] == I[None, :]
    ga, gb = torch.nonzero(tri & same, as_tuple=True); na, nb = torch.nonzero(tri & ~same, as_tuple=True)
    pos = S[ga, gb]; neg = S[na, nb]; o = torch.argsort(neg, descending=True); neg, na, nb = neg[o], na[o], nb[o]
    Wt = torch.from_numpy(W.astype(np.float64)).to(DEV); ig = I[ga]
    top = min(len(neg), max(100000, int(0.02 * len(neg)))); ia, ib = I[na[:top]], I[nb[:top]]
    cnt = torch.bincount(I, minlength=Wt.shape[1]).double()
    res = []
    for b0 in range(0, len(Wt), 50):
        w = Wt[b0:b0 + 50]
        c = w * cnt[None]; csum = c.sum(1, keepdim=True)
        tot = (csum ** 2 - (c ** 2).sum(1, keepdim=True)) / 2
        # impostor weight = sum over cross-identity image pairs of w_i w_j = ((sum c)^2 - sum c^2) / 2
        cum = (w[:, ia] * w[:, ib]).cumsum(1)
        k = torch.searchsorted(cum.contiguous(), (far * tot).contiguous(), right=True).clamp(max=top - 1)
        tau = torch.nextafter(neg[k[:, 0]], torch.tensor(float("inf"), device=DEV))
        wg = w[:, ig]; res.append((100 * (wg * (pos[None] >= tau[:, None]).double()).sum(1) / wg.sum(1)).cpu().numpy())
    return np.concatenate(res)


# ------------------------------------------------------------------------------------------- methods
def leace_fits(bb, vs, xv_cacd_dup):
    """Six LEACE fits for FG-NET and, per CACD-VS fold, six fold-excluded fits. Returns erasure callables."""
    S, _ = S5.load(bb)
    X, ids, ages = S3.train_arrays(S)
    cd = S["cacd"]["df"]; tr_c = S["cacd"]["tr"]
    cacd_rows = np.where(tr_c)[0]  # rows of X that come from CACD are the first len(cacd_rows)
    names = np.unique(ids); bins = np.digitize(ages, np.arange(10, 80, 10)); Z_all = np.eye(bins.max() + 1)[bins]
    fold_excl = {}
    for k in range(10):
        fk = vs[vs.fold == k]
        nm = set(fk[fk.match_cos > 0.95].name.astype(str))
        ex = np.zeros(len(X), bool)
        ex[:len(cacd_rows)] |= np.isin(cd.name.values[cacd_rows].astype(str), list(nm))
        dup = xv_cacd_dup[k]; ex[:len(cacd_rows)] |= np.isin(cacd_rows, dup)
        fold_excl[k] = ex
    fits = {"all": [], **{k: [] for k in range(10)}}
    for sd in SEEDS:
        keep = set(np.random.default_rng(sd).choice(names, size=int(0.8 * len(names)), replace=False))
        mk = np.isin(ids, list(keep))
        fits["all"].append(S3.leace_fit(X[mk], ids[mk], Z_all[mk]))
        for k in range(10):
            m2 = mk & ~fold_excl[k]
            fits[k].append(S3.leace_fit(X[m2], ids[m2], Z_all[m2]))
    return fits, {k: int(v.sum()) for k, v in fold_excl.items()}


def apply_leace_vs(fits, xv, vs, sd_idx):
    """CACD-VS: each image erased by the fit that excluded its own fold."""
    out = np.zeros_like(xv)
    for k in range(10):
        m = vs.fold.values == k; out[m] = nrm(fits[k][sd_idx](xv[m], 1.0))
    return out


def main(B):
    vs = pd.read_csv(f"{E}/cacdvs_matched.csv"); fg = pd.read_csv(f"{E}/fgnet.csv")
    ep = Endpoints(vs, fg, B)
    _, xc_arc = data.load("cacd"); cd = pd.read_csv(f"{E}/cacd.csv")
    tr_c, _ = data.cacd_split(cd)
    # near-duplicates of each fold's CACD-VS images among CACD rows (ArcFace space, cosine > 0.9)
    _, xv_arc = data.load("cacdvs"); Xt = torch.from_numpy(xc_arc).to(DEV); dup = {}
    for k in range(10):
        q = torch.from_numpy(xv_arc[vs.fold.values == k]).to(DEV)
        dup[k] = torch.cat([torch.nonzero(((q[i:i + 200] @ Xt.T) > 0.9).any(0)).flatten() for i in range(0, len(q), 200)]).unique().cpu().numpy()
    del Xt
    res = {"design": "docs/DECISIONS.md 2026-11-06", "B": B, "backbones": {},
           "near_duplicate_rows_per_fold": {k: int(len(v)) for k, v in dup.items()}}
    rows = []
    for bb in BBS:
        t = time.time(); x = load_test(bb); xv, xf = x["cacdvs"], x["fgnet"]
        fits, n_ex = leace_fits(bb, vs, dup)
        arms = {"frozen": [(xv, xf)], "dba_k5": [(S4.dba(xv, K), S4.dba(xf, K))]}
        arms["leace"] = [(apply_leace_vs(fits, xv, vs, i), nrm(fits["all"][i](xf, 1.0))) for i in range(len(SEEDS))]
        arms["leace+dba_k5"] = [(S4.dba(a, K), S4.dba(b, K)) for a, b in arms["leace"]]
        out = {"n_excluded_train_rows_per_fold": n_ex, "arms": {}}
        boots = {}
        for name, lst in arms.items():
            vals = [ep.point(a, b)[0] for a, b in lst]
            keys = [k for k in vals[0] if not k.endswith("_n") and not k.startswith(("cacdvs_ap_n", "fgnet_ap_n"))]
            out["arms"][name] = {"mean": {k: float(np.mean([v[k] for v in vals])) for k in vals[0]},
                                 "sd": {k: float(np.std([v[k] for v in vals], ddof=1)) if len(vals) > 1 else 0.0 for k in keys},
                                 "per_fit": vals if len(vals) > 1 else None}
            for i, v in enumerate(vals):
                rows.append(dict(backbone=bb, arm=name, fit=i, **v))
            # bootstrap on the representative embedding (mean of fits, renormalised, for LEACE arms)
            rv = nrm(np.mean([a for a, _ in lst], 0)); rf = nrm(np.mean([b for _, b in lst], 0))
            boots[name] = ep.boot(rv, rf)
        out["bootstrap"] = {}
        for name in ("dba_k5", "leace", "leace+dba_k5"):
            out["bootstrap"][name] = {}
            for e in PRIMARY + [NONINF]:
                d = boots[name][e] - boots["frozen"][e]
                p = float(min(1.0, 2 * min((d[1:] <= 0).mean(), (d[1:] >= 0).mean())))
                out["bootstrap"][name][e] = dict(delta=float(d[0]), ci95=[float(np.percentile(d[1:], 2.5)), float(np.percentile(d[1:], 97.5))], p=p)
        res["backbones"][bb] = out
        pd.DataFrame(rows).to_csv(f"{OUT}/final_test_rows.csv", index=False)
        json.dump(res, open(f"{OUT}/final_test.json", "w"), indent=1, default=float)
        print(bb, "done", round(time.time() - t), "s", flush=True)
    # Holm within each method over backbones x primary endpoints
    for name in ("dba_k5", "leace", "leace+dba_k5"):
        tests = [(bb, e, res["backbones"][bb]["bootstrap"][name][e]["p"]) for bb in BBS for e in PRIMARY]
        order = sorted(range(len(tests)), key=lambda i: tests[i][2]); m = len(tests); running = 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (m - rank) * tests[i][2]))
            bb, e, _ = tests[i]; res["backbones"][bb]["bootstrap"][name][e]["p_holm"] = running
        for bb in BBS:
            ni = res["backbones"][bb]["bootstrap"][name][NONINF]; ni["noninferior_margin_-0.3"] = bool(ni["ci95"][0] > -0.3)
    json.dump(res, open(f"{OUT}/final_test.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000)
