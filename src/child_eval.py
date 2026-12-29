"""Round 2b: child-to-adult scoring of LoRA adapters on a labelled pool, each arm without and with DBA (k 5, pool = the
scored images, unlabelled).

Pools: agedb_dev (development gate; young = age < 18, adult = age >= 25, ages 18-24 left out) and lag (test; young =
the y/ folder; with LAG_CLEAN=1 only identities that match no training identity, see prep_agedb.py).
Endpoints: rank1_y2a (young probes vs gallery of every adult image), rank1_a2y, TAR at FAR 1e-3 on young-adult pairs.
Arms: frozen; then "label=dir" pairs, each dir holding <bb>_lora_s<seed>.pt LoRA adapters (r 8, alpha 16, all layers).
usage: python src/child_eval.py <pool> <bb> label=dir [label=dir ...]
"""
import glob, json, os, re, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(__file__))
import common as K, evaluate as EV, lora  # noqa: E402
from train import embed, load_model  # noqa: E402

POOL, BB = sys.argv[1], sys.argv[2]; ARMS = [x.split("=", 1) for x in sys.argv[3:]]
OUT = os.environ.get("OUT", "/tmp"); dev = "cuda" if torch.cuda.is_available() else "cpu"
if POOL == "agedb_dev":
    d = pd.read_csv(f"{K.E}/agedb.csv"); X, _ = K.crops("agedb"); keep = (d.split.values == "dev") & ((d.age.values < 18) | (d.age.values >= 25))
    young = d.age.values[keep] < 18; names = d.name.values[keep]; rows = np.where(keep)[0]
else:
    d = pd.read_csv(f"{K.E}/lag.csv"); X, _ = K.crops("lag")
    keep = np.load(f"{K.E}/lag_clean.npy") if os.environ.get("LAG_CLEAN") == "1" else np.ones(len(d), bool)
    young = d.young.values[keep].astype(bool); names = d.name.values[keep]; rows = np.where(keep)[0]
_, idn = np.unique(names, return_inverse=True)


def endpoints(x):
    Y, A = np.where(young)[0], np.where(~young)[0]; S = x[Y] @ x[A].T
    hy = idn[A][S.argmax(1)] == idn[Y]; ha = idn[Y][S.argmax(0)] == idn[A]
    same = idn[Y][:, None] == idn[A][None, :]; g, imp = S[same], np.sort(S[~same])[::-1]
    tau = np.nextafter(imp[int(np.floor(1e-3 * len(imp)))], np.inf)
    return {"rank1_y2a": 100 * hy.mean(), "rank1_a2y": 100 * ha.mean(), "tar1e-3": 100 * float((g >= tau).mean())}


def adapters(path):
    return [(int(re.search(r"_s(\d+)\.pt$", f).group(1)), f) for f in sorted(glob.glob(f"{path}/{BB}_lora_s*.pt"))]


res = []; xs = np.asarray(X[rows])
for label, path in [("frozen", None)] + ARMS:
    for s, f in ([(0, None)] if path is None else adapters(path)):
        m = load_model(BB, dev)
        if f:
            lora.apply(m, "lora", frac=1.0, r=8, alpha=16.0); st = torch.load(f, map_location=dev)
            miss = m.load_state_dict({k: v.float() for k, v in st.items()}, strict=False); assert not miss.unexpected_keys
        m.eval(); x = embed(m, xs, dev)
        for tag, xx in (("", x), ("+dba", EV.dba(x, 5))):
            res.append(dict(pool=POOL, backbone=BB, arm=label + tag, seed=s, **endpoints(xx)))
        del m
        print("done", label, s, flush=True)
T = pd.DataFrame(res); T.to_csv(f"{OUT}/child_eval_{POOL}_{BB}.csv", index=False)
Sm = T.drop(columns=["pool", "backbone", "seed"]).groupby("arm").agg(["mean", "std", "count"]).round(2)
print(Sm.to_string()); json.dump({"n_young": int(young.sum()), "n_adult": int((~young).sum()), "ids": int(idn.max() + 1),
                                  "summary": T.drop(columns=["pool", "backbone", "seed"]).groupby("arm").mean().round(2).reset_index().to_dict("records")},
                                 open(f"{OUT}/child_eval_{POOL}_{BB}.json", "w"), indent=1)
