"""Screen 5 (decided at the Screen 4b gate, 2026-11-06): confirmation screen for the two-part claim.

Part 1  DBA (database-side augmentation over the unlabelled evaluation pool; transductive), k = 5 and 10.
Part 2  LEACE age erasure on the frozen embedding, expected to help only when the embedding still carries age.

Backbones (frozen): ArcFace IR101 WF4M, AdaFace IR101 WF12M, AdaFace IR50 CASIA, AdaFace IR18 CASIA.
Training data for LEACE: CACD-train + B3FD-train identities with an age span >= 5 years (IMDB-Clean is left out:
after the evaluation-identity exclusion it adds only 267 identities). Six fits per LEACE variant, each on a random
80 % of the training identities (seeds 0-5), give the seed-to-seed spread.

Per backbone:
  age read-out  ridge regressor fitted on training images, MAE and R^2 on B3FD-dev and CACD-dev (identity-disjoint);
  LEACE         targets: 10-year bins, 5-year bins, continuous age; alpha 1.0 (and 0.5 for 10-year bins);
  combination   LEACE (10-year bins) followed by DBA k = 5;
  bootstrap     paired, 1,000 replicates: identity level on the B3FD-dev all-pairs protocol (TAR at FAR 1e-4 / 1e-5;
                all, gap >= 20, child), pair level on AgeDB-30 and CALFW (TAR at FAR 1e-3, 10-fold accuracy).

usage: python pilot/screen5.py <backbones comma-separated> [B]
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
from aifr import data, metrics  # noqa: E402

OUT = os.environ.get("OUT", "/tmp"); E = data.E; DEV = S3.DEV
STAGE = "screen5"
SEEDS = int(os.environ.get("SEEDS", 6))


def nrm(x):
    n = np.linalg.norm(x, axis=1, keepdims=True); n[n == 0] = 1
    return (x / n).astype(np.float32)


def load(bb):
    os.environ["AIFR_BB"] = "" if bb == "arcface_ir101" else bb
    S = {}
    for ds in ("cacd", "b3fd"):
        df = pd.read_csv(f"{E}/{ds}.csv"); z = np.load(f"{E}/{ds}{data.bb_suffix()}.npz")
        x = nrm(z["orig"].astype(np.float32) + z["flip"].astype(np.float32))
        if ds == "cacd":
            tr, dv = data.cacd_split(df)
        else:
            keep = df.excluded.values == 0
            tr, dv = data.cacd_split(df, exclude_names=set(df.name[~keep]))
            multi = df.name.map(df.name.value_counts()).values >= 2
            tr, dv = tr & multi, dv & multi
        s = df[tr].groupby("name").age.agg(lambda a: a.max() - a.min())
        tr = tr & df.name.isin(set(s.index[s >= 5])).values
        S[ds] = dict(df=df, x=x, tr=tr, dv=dv, mid=None)
    lfw = {}
    for name in ("agedb_30", "calfw"):
        z = np.load(data.lfw_path(name)); lfw[name] = dict(x=nrm(z["x"].astype(np.float32)), lab=z["lab"], mid=None)
    os.environ["AIFR_BB"] = ""
    return S, lfw


def age_readout(S):
    X, ids, ages = S3.train_arrays(S)
    f = S3.age_regressor(X, ages)
    r = {}
    for ds, v in S.items():
        a = v["df"].age.values[v["dv"]].astype(float); p = f(v["x"][v["dv"]])
        r[f"{ds}_age_mae"] = float(np.abs(p - a).mean()); r[f"{ds}_age_mae_meanpred"] = float(np.abs(a - ages.mean()).mean())
        r[f"{ds}_age_r2"] = float(1 - ((p - a) ** 2).sum() / ((a - a.mean()) ** 2).sum())
    return r


# --------------------------------------------------------------------------------------------- bootstrap
class Boot:
    """Paired identity-level bootstrap on the B3FD-dev all-pairs protocol (as pilot/boot4.py) and pair-level on LFW-family."""

    def __init__(self, S, lfw, B):
        df, dv = S["b3fd"]["df"], S["b3fd"]["dv"]; m = np.where(dv)[0]; self.m = m
        ages = df.age.values[m].astype(np.float32)
        _, idn = np.unique(df.name.values[m], return_inverse=True); nid = idn.max() + 1
        self.sel = np.sort(np.random.default_rng(0).choice(len(m), size=min(6000, len(m)), replace=False))
        order = np.argsort(idn, kind="stable"); cuts = np.flatnonzero(np.diff(idn[order])) + 1
        A, Bp = [], []
        for g in np.split(order, cuts):
            if len(g) > 1:
                i, j = np.triu_indices(len(g), 1); A.append(g[i]); Bp.append(g[j])
        self.A = torch.from_numpy(np.concatenate(A)).to(DEV); self.Bp = torch.from_numpy(np.concatenate(Bp)).to(DEV)
        a, b = self.A.cpu().numpy(), self.Bp.cpu().numpy()
        self.sub = {"all": np.ones(len(a), bool), "gap>=20": np.abs(ages[a] - ages[b]) >= 20, "child": np.minimum(ages[a], ages[b]) < 13}
        It = torch.from_numpy(idn).to(DEV); st = torch.from_numpy(self.sel).to(DEV)
        self.tri = torch.triu(torch.ones(len(st), len(st), dtype=torch.bool, device=DEV), 1) & (It[st][:, None] != It[st][None, :])
        self.ia, self.ib = [t[self.tri] for t in torch.meshgrid(It[st], It[st], indexing="ij")]
        W = np.random.default_rng(1).multinomial(nid, np.ones(nid) / nid, size=B).astype(np.float32)
        self.W = torch.cat([torch.ones(1, nid), torch.from_numpy(W)]).to(DEV); self.gA = It[self.A]
        self.lab = {k: v["lab"] for k, v in lfw.items()}
        n = len(next(iter(self.lab.values())))
        self.pidx = {k: np.vstack([np.arange(len(l)), np.random.default_rng(2).integers(0, len(l), size=(B, len(l)))]) for k, l in self.lab.items()}
        _ = n

    def b3fd(self, x):
        xd = torch.from_numpy(x[self.m]).to(DEV)
        neg = (xd[self.sel] @ xd[self.sel].T)[self.tri]; pos = (xd[self.A] * xd[self.Bp]).sum(1)
        o = torch.argsort(neg, descending=True); neg = neg[o]; na, nb = self.ia[o], self.ib[o]
        out = {}
        for far in (1e-4, 1e-5):
            vals = {k: [] for k in self.sub}
            for b0 in range(0, len(self.W), 25):
                W = self.W[b0:b0 + 25]
                tot = (W[:, na].double() * W[:, nb].double()).sum(1, keepdim=True)
                top = min(len(neg), max(200000, int(0.01 * len(neg))))
                cum = (W[:, na[:top]].double() * W[:, nb[:top]].double()).cumsum(1)
                k = torch.searchsorted(cum.contiguous(), (far * tot).contiguous(), right=True).clamp(max=top - 1)
                tau = torch.nextafter(neg[k[:, 0]], torch.tensor(float("inf"), device=DEV))
                wg = W[:, self.gA]; hit = (pos[None, :] >= tau[:, None]).float()
                for sn, msk in self.sub.items():
                    mt = torch.from_numpy(msk).to(DEV)
                    vals[sn].append((100 * (wg[:, mt] * hit[:, mt]).sum(1) / wg[:, mt].sum(1)).cpu().numpy())
            for sn in self.sub:
                out[f"b3fd_T{far:.0e}[{sn}]"] = np.concatenate(vals[sn])
        return out

    def lfwfam(self, lx):
        out = {}
        for k, x in lx.items():
            lab = self.lab[k]; n = len(lab); sc = np.sum(x[:n] * x[n:], 1); fold = np.arange(n) * 10 // n
            out[f"{k}_tar1e-3"] = np.array([100 * metrics.tar_at_far(sc[i], lab[i], 1e-3) for i in self.pidx[k]])
            acc_correct = metrics.kfold_accuracy(sc, lab, fold)[2].astype(float)  # per-pair correctness at the 10-fold thresholds
            out[f"{k}_acc"] = np.array([100 * acc_correct[i].mean() for i in self.pidx[k]])
        return out


def summarise_boot(base, arm):
    r = {}
    for k in base:
        d = arm[k] - base[k]
        r[k] = dict(delta=round(float(d[0]), 2), ci95=[round(float(np.percentile(d[1:], q)), 2) for q in (2.5, 97.5)],
                    p_le0=round(float((d[1:] <= 0).mean()), 4))
    return r


# ------------------------------------------------------------------------------------------------ driver
def flush(rows, tag, r):
    pd.DataFrame(rows).to_csv(f"{OUT}/{STAGE}.csv", index=False)
    print(tag, {k: round(v, 2) for k, v in r.items() if isinstance(v, float)}, flush=True)


def dba_eval_sets(S, lfw, k):
    xs = {}
    for name, v in S.items():
        x = v["x"].copy(); x[v["dv"]] = S4.dba(v["x"][v["dv"]], k); xs[name] = x
    return xs, {n: S4.dba(v["x"], k) for n, v in lfw.items()}


def run_backbone(bb, rows, boots, readout, B):
    S, lfw = load(bb)
    sets = {}
    for name, v in S.items():
        f = f"{E}/{name}_devpairs.csv"
        if not os.path.exists(f):
            data.dev_pairs(v["df"], v["dv"]).to_csv(f, index=False)
        sets[name] = (pd.read_csv(f), v["dv"], v["df"])
    readout[bb] = age_readout(S); print(bb, "age read-out", readout[bb], flush=True)
    bt = Boot(S, lfw, B)
    X, ids, ages = S3.train_arrays(S)
    xs0 = {k: v["x"] for k, v in S.items()}; lx0 = {k: v["x"] for k, v in lfw.items()}

    def add(cfg, fam, xs, lx, seed=0, boot=False):
        r = S3.evaluate(S, sets, lfw, xs, lx)
        rows.append(dict(backbone=bb, config=cfg, family=fam, seed=seed, **r)); flush(rows, f"{bb} {cfg} {seed}", r)
        if boot:
            boots.setdefault(bb, {})[cfg] = {**bt.b3fd(xs["b3fd"]), **bt.lfwfam(lx)}

    add("frozen", "baseline", xs0, lx0, seed=-1, boot=True)
    targets = {"bins10": np.digitize(ages, np.arange(10, 80, 10)), "bins5": np.digitize(ages, np.arange(5, 85, 5)), "cont": None}
    variants = [("bins10", 1.0), ("bins5", 1.0), ("cont", 1.0), ("bins10", 0.5)]
    names = np.unique(ids)
    for tgt, alpha in variants:
        for sd in range(SEEDS):
            keep = set(np.random.default_rng(100 + sd).choice(names, size=int(0.8 * len(names)), replace=False))
            mk = np.isin(ids, list(keep))
            t = targets[tgt]
            Z = ages[mk, None].astype(np.float64) if t is None else np.eye(t.max() + 1)[t[mk]]
            f = S3.leace_fit(X[mk], ids[mk], Z)
            xs = {k: nrm(f(v, alpha)) for k, v in xs0.items()}; lx = {k: nrm(f(v, alpha)) for k, v in lx0.items()}
            cfg = f"leace_{tgt}_a{alpha}"
            add(cfg, "inductive", xs, lx, seed=sd, boot=(sd == 0 and tgt == "bins10" and alpha == 1.0))
            if tgt == "bins10" and alpha == 1.0:  # combination: erasure, then DBA over the erased pool
                xsd, lxd = {}, {}
                for name, v in S.items():
                    x = xs[name].copy(); x[v["dv"]] = S4.dba(xs[name][v["dv"]], 5); xsd[name] = x
                lxd = {n: S4.dba(v, 5) for n, v in lx.items()}
                add("leace_bins10_a1.0+dba_k5", "transductive", xsd, lxd, seed=sd, boot=(sd == 0))
    for k in (5, 10):
        xs, lx = dba_eval_sets(S, lfw, k)
        add(f"dba_k{k}", "transductive", xs, lx, boot=True)


def main(bbs, B):
    rows, boots, readout = [], {}, {}
    for bb in bbs:
        t = time.time(); run_backbone(bb, rows, boots, readout, B)
        summ = {b: {c: summarise_boot(v["frozen"], a) for c, a in v.items() if c != "frozen"} for b, v in boots.items()}
        json.dump(dict(readout=readout, bootstrap=summ, B=B), open(f"{OUT}/{STAGE}_boot.json", "w"), indent=1)
        print(bb, "done in", round(time.time() - t), "s", flush=True)
    df = pd.DataFrame(rows)
    met = [c for c in df.columns if c not in ("backbone", "config", "family", "seed") and df[c].dtype != object]
    with open(f"{OUT}/{STAGE}_summary.md", "w") as fh:
        fh.write(f"# {STAGE}\n\nAge read-out (ridge, dev):\n\n{pd.DataFrame(readout).T.round(3).to_markdown()}\n\n")
        for bb, g in df.groupby("backbone", sort=False):
            base = g[g.config == "frozen"][met].iloc[0]; gg = g[g.config != "frozen"].groupby("config", sort=False)[met]
            fh.write(f"## {bb}\n\nMean minus frozen:\n\n{(gg.mean() - base).round(2).T.to_markdown()}\n\nSD over seeds:\n\n{gg.std().round(2).T.to_markdown()}\n\n")


if __name__ == "__main__":
    main(sys.argv[1].split(","), int(sys.argv[2]) if len(sys.argv) > 2 else 1000)
