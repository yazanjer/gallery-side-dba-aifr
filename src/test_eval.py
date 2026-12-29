"""Single test evaluation of the frozen Study 3 design (docs/DECISIONS.md, frozen 17 Dec 2026).

Test sets: CACD-VS (10-fold protocol + all-pairs) and FG-NET (rank-1 LOO, gap strata), with the Study 1 endpoint code
(pilot/final_test.py of the pinned harness). Arms per backbone: frozen, LoRA, last, full (6 seeds each), each also with
DBA k=5 (pool = the test corpus itself, unlabelled).
Inference: (1) one-sample t-test of the 6 seed values against frozen, Holm over backbones x methods x primary endpoints;
(2) identity-level paired bootstrap (B replicates) of the seed-averaged delta, 95 % CI.
Rows that have no crop (failed alignment) take the Study 1 cached frozen embedding in every arm (neutral).
usage: python src/test_eval.py <test_emb root: <root>/<bb>/test_emb/<run>/test_{cacdvs,fgnet}.npy> [B]
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy import stats
_H = os.environ.get("HARNESS", "harness"); sys.path.insert(0, _H + "/pilot"); sys.path.insert(0, _H + "/src"); sys.path.insert(0, os.path.dirname(__file__))
import final_test as FT  # noqa: E402
import screen4a as S4  # noqa: E402
import common as K  # noqa: E402

ROOT = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
OUT = os.environ.get("OUT", "/tmp"); E = FT.E
PRIMARY = FT.PRIMARY + ["cacdvs_acc"]
METH = ["lora", "last", "full"]


def load(bb, run):
    out = {}
    for ds in ("cacdvs", "fgnet"):
        co, cf = K.cached(ds, bb); base = K.nrm(co + cf).astype(np.float32)
        _, idx = K.crops(ds); x = base.copy()
        x[idx] = np.load(f"{ROOT}/{bb}/test_emb/{run}/test_{ds}.npy").astype(np.float32)
        out[ds] = K.nrm(x); out[ds + "_missing"] = int(len(base) - len(idx))
    return out


vs = pd.read_csv(f"{E}/cacdvs_matched.csv"); fg = pd.read_csv(f"{E}/fgnet.csv")
ep = FT.Endpoints(vs, fg, B)
res, rows, tests = {"design": "docs/DECISIONS.md (frozen 2026-12-17)", "B": B}, [], []
for bb in ("ir50", "ir101"):
    arms = {}
    fz = load(bb, f"{bb}_frozen_s0"); res[f"{bb}_missing_rows"] = {d: fz[d + "_missing"] for d in ("cacdvs", "fgnet")}
    arms["frozen"] = [(fz["cacdvs"], fz["fgnet"])]
    for m in METH:
        arms[m] = []
        for s in range(6):
            x = load(bb, f"{bb}_{m}_s{s}"); arms[m].append((x["cacdvs"], x["fgnet"]))
    for m in list(arms):
        arms[m + "+dba"] = [(S4.dba(a, 5), S4.dba(b, 5)) for a, b in arms[m]]
    pt, bt = {}, {}
    for m, lst in arms.items():
        pt[m] = [ep.point(a, b)[0] for a, b in lst]
        for i, v in enumerate(pt[m]): rows.append(dict(backbone=bb, arm=m, seed=i, **v))
        bt[m] = {e: np.mean([ep.boot(a, b)[e] for a, b in lst], 0) for e in PRIMARY}
        print(bb, m, "done", flush=True)
    for m in METH + [x + "+dba" for x in METH] + ["frozen+dba"]:
        ref = "frozen+dba" if m.endswith("+dba") and m != "frozen+dba" else "frozen"
        for e in PRIMARY:
            d = np.array([v[e] for v in pt[m]]) - pt[ref][0][e]
            p_t = stats.ttest_1samp(d, 0).pvalue if len(d) > 1 and d.std() > 0 else float("nan")
            db = bt[m][e] - bt[ref][e]
            p_b = float(min(1.0, 2 * min((db[1:] <= 0).mean(), (db[1:] >= 0).mean())))
            tests.append(dict(backbone=bb, arm=m, ref=ref, endpoint=e, mean=float(np.mean([v[e] for v in pt[m]])),
                              sd=float(np.std([v[e] for v in pt[m]], ddof=1)) if len(d) > 1 else 0.0, ref_value=pt[ref][0][e],
                              delta=float(d.mean()), p_seed=p_t, delta_boot=float(db[0]),
                              ci95=[float(np.percentile(db[1:], 2.5)), float(np.percentile(db[1:], 97.5))], p_boot=p_b))
for key in ("p_seed", "p_boot"):
    fam = [t for t in tests if t["endpoint"] in FT.PRIMARY and not np.isnan(t[key])]
    fam.sort(key=lambda t: t[key]); run = 0.0
    for i, t in enumerate(fam):
        run = max(run, min(1.0, (len(fam) - i) * t[key])); t[key + "_holm"] = run
res["tests"] = tests
pd.DataFrame(rows).to_csv(f"{OUT}/test_rows.csv", index=False)
json.dump(res, open(f"{OUT}/test_eval.json", "w"), indent=1, default=float)
print("TEST_EVAL_DONE")
