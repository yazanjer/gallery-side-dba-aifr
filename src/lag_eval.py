"""Round 2: single scoring of the untouched LAG test set (protocol fixed in docs/DECISIONS.md, section "Round 2").

Arms per backbone: frozen, and the round-1 models LoRA / last stage / full (6 seeds, adapters from the private HF
copy aifr-lora-weights), each without and with DBA (k = 5, pool = all LAG images, unlabelled).
Endpoints (LAG has no ages, only young/adult folders):
  lag_rank1_y2a  primary: each young image is a probe, the gallery holds every adult image of all identities;
  lag_rank1_a2y  adult probes against a gallery of all young images;
  lag_tar1e-3, lag_tar1e-4  young-adult pairs: genuine = same identity, impostor = all different-identity pairs.
Inference: frozen vs each method (one-sample t over 6 seeds; identity-level paired bootstrap of the seed-averaged
difference, B = 1000, 95 % CI), frozen + DBA vs frozen (bootstrap); Holm over all primary comparisons.
usage: python src/lag_eval.py <weights root: <root>/<bb>/weights/<bb>_<method>_s<seed>.pt>
"""
import json, os, sys
import numpy as np, pandas as pd, torch
from scipy import stats
sys.path.insert(0, os.path.dirname(__file__))
import common as K, evaluate as EV, lora  # noqa: E402
from train import embed, load_model  # noqa: E402

ROOT = sys.argv[1]; B = 1000; OUT = os.environ.get("OUT", "/tmp"); dev = "cuda" if torch.cuda.is_available() else "cpu"
CFG = {"lora": dict(frac=1.0, r=8, alpha=16.0), "last": dict(frac=0.1), "full": dict()}
df = pd.read_csv(f"{K.E}/lag.csv"); X, _ = K.crops("lag")
if os.environ.get("LAG_CLEAN") == "1":  # primary set: identities that match no training identity (src/prep_agedb.py)
    keep = np.load(f"{K.E}/lag_clean.npy"); df = df[keep].reset_index(drop=True); X = np.asarray(X)[keep]
    OUT = OUT + "/clean"; os.makedirs(OUT, exist_ok=True)
_, idn = np.unique(df.name.values, return_inverse=True); young = df.young.values.astype(bool)


def per_probe(x):
    """Per-probe hits (y2a, a2y) and the young-adult genuine/impostor score arrays."""
    Y, A = np.where(young)[0], np.where(~young)[0]
    S = x[Y] @ x[A].T
    hy = idn[A][S.argmax(1)] == idn[Y]; ha = idn[Y][S.argmax(0)] == idn[A]
    same = idn[Y][:, None] == idn[A][None, :]
    return hy, ha, S[same], S[~same], Y, A


def endpoints(x):
    hy, ha, g, imp, Y, A = per_probe(x); imp = np.sort(imp)[::-1]; r = {"lag_rank1_y2a": 100 * hy.mean(), "lag_rank1_a2y": 100 * ha.mean()}
    for far, tag in ((1e-3, "1e-3"), (1e-4, "1e-4")):
        tau = np.nextafter(imp[int(np.floor(far * len(imp)))], np.inf); r[f"lag_tar{tag}"] = 100 * float((g >= tau).mean())
    return r, hy, Y


def boot(h_a, h_b, Y, rng):
    """Identity-level paired bootstrap of mean(h_a - h_b) over young probes."""
    ids = idn[Y]; u = np.unique(ids); d = (h_a.astype(float) - h_b.astype(float)); sums = np.bincount(np.searchsorted(u, ids), d, len(u)); cnt = np.bincount(np.searchsorted(u, ids), None, len(u))
    bs = []
    for _ in range(B):
        s = rng.integers(0, len(u), len(u)); bs.append(100 * sums[s].sum() / cnt[s].sum())
    bs = np.array(bs); return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(2 * min((bs <= 0).mean(), (bs >= 0).mean()))


rng = np.random.default_rng(0); res = {"n_images": len(df), "n_young": int(young.sum()), "B": B}; rows = []; tests = []
for bb in ("ir50", "ir101"):
    hits = {}
    for meth in ["frozen"] + list(CFG):
        avail = [s for s in range(6) if os.path.exists(f"{ROOT}/{bb}/weights/{bb}_{meth}_s{s}.pt")]
        res.setdefault("seeds_available", {})[f"{bb}_{meth}"] = avail
        for s in ([0] if meth == "frozen" else avail):
            m = load_model(bb, dev)
            if meth != "frozen":
                lora.apply(m, meth, **CFG[meth]); st = torch.load(f"{ROOT}/{bb}/weights/{bb}_{meth}_s{s}.pt", map_location=dev)
                miss = m.load_state_dict({k: v.float() for k, v in st.items()}, strict=False); assert not miss.unexpected_keys, miss.unexpected_keys[:3]
            m.eval(); x = embed(m, X, dev)
            for tag, xx in (("", x), ("+dba", EV.dba(x, 5))):
                r, hy, Y = endpoints(xx); rows.append(dict(backbone=bb, arm=meth + tag, seed=s, **r)); hits[(meth + tag, s)] = hy
            del m; torch.cuda.empty_cache() if dev == "cuda" else None
            print("done", bb, meth, s, flush=True)
    T = pd.DataFrame(rows); T = T[T.backbone == bb]
    f0 = T[T.arm == "frozen"].lag_rank1_y2a.values[0]; fd = T[T.arm == "frozen+dba"].lag_rank1_y2a.values[0]
    lo, hi, pb = boot(hits[("frozen+dba", 0)], hits[("frozen", 0)], Y, rng)
    tests.append(dict(backbone=bb, comparison="frozen+dba vs frozen", diff=fd - f0, ci_lo=lo, ci_hi=hi, p_boot=pb, p_t=None))
    for meth in CFG:
        for tag, ref, refv in (("", "frozen", f0), ("+dba", "frozen+dba", fd)):
            v = T[T.arm == meth + tag].lag_rank1_y2a.values; t = stats.ttest_1samp(v, refv)
            mh = np.mean([hits[(meth + tag, s)] for s in res["seeds_available"][f"{bb}_{meth}"]], 0)
            lo, hi, pb = boot(mh, hits[(ref, 0)], Y, rng)
            tests.append(dict(backbone=bb, comparison=f"{meth}{tag} vs {ref}", n_seeds=len(v), diff=float(v.mean() - refv), sd=float(v.std(ddof=1)), ci_lo=lo, ci_hi=hi, p_boot=pb, p_t=float(t.pvalue)))
Tt = pd.DataFrame(tests); p = Tt[["p_t", "p_boot"]].max(axis=1, skipna=True).values
o = np.argsort(p); adj = np.empty_like(p); run = 0
for r_, i in enumerate(o):
    run = max(run, min(1, (len(p) - r_) * p[i])); adj[i] = run
Tt["p_holm"] = adj
pd.DataFrame(rows).to_csv(f"{OUT}/lag_rows.csv", index=False); Tt.to_csv(f"{OUT}/lag_tests.csv", index=False)
res["summary"] = pd.DataFrame(rows).groupby(["backbone", "arm"]).mean(numeric_only=True).round(2).drop(columns="seed").reset_index().to_dict("records")
res["tests"] = Tt.round(4).to_dict("records"); json.dump(res, open(f"{OUT}/lag_eval.json", "w"), indent=1)
print(Tt.round(3).to_string())
