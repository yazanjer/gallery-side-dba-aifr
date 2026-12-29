"""Label-free pseudo-pair quality on B3FD-dev (diagnostic, development data): precision of mutual-kNN pairs in the
DBA space against the (1 - q) quantile threshold of random-pair cosines, and how many correct pairs span >= 20 years."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import common as K, evaluate as EV  # noqa: E402
from pool_adapt import load_pool, mutual_knn  # noqa: E402
out = {}
for bb in ("ir50", "ir101"):
    import pandas as pd
    df = pd.read_csv(f"{K.E}/b3fd.csv"); _, dv = K.b3fd_masks(df); co, cf = K.cached("b3fd", bb)
    rows = np.where(dv)[0]; x = K.nrm(co[rows] + cf[rows]); ids = df.name.values[rows]; ages = df.age.values[rows].astype(float)
    z = EV.dba(x, 5)
    for k in (3, 5, 10):
        for q in (0.0, 1e-2, 1e-3, 1e-4):
            nb, _, thr = mutual_knn(z, k, EV.DEV, q, np.random.default_rng(0))
            pr = [(ids[i] == ids[j], abs(ages[i] - ages[j])) for i in range(len(nb)) for j in nb[i] if i < j]
            c = np.array([bool(p[0]) for p in pr], dtype=bool); g = np.array([p[1] for p in pr], dtype=float)
            out[f"{bb}|k{k}|q{q}"] = dict(thr=round(thr, 4), pairs=len(pr), precision=round(float(c.mean()), 4) if len(pr) else None,
                                         nodes=int(sum(1 for v in nb if v)), correct_gap20=int(((g >= 20) & c).sum()), wrong=int((~c).sum()))
            print(bb, k, q, out[f"{bb}|k{k}|q{q}"], flush=True)
json.dump(out, open(os.environ.get("OUT", "/tmp") + "/edge_diag.json", "w"), indent=1)
