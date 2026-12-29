"""Summarise the round 2 pilot: per backbone, setting and round, mean +/- SD over seeds of the dev measures, and the gate
(PA-LoRA + DBA minus frozen + DBA on B3FD-dev rank-1 with gap >= 20)."""
import glob, json, sys, collections
import numpy as np

D = sys.argv[1]; rows = collections.defaultdict(list); base = {}
KEYS = ["dba_b3fd_dev_rank1_gap>=20", "b3fd_dev_rank1_gap>=20", "dba_b3fd_dev_tar1e-5[gap>=20]", "b3fd_dev_tar1e-5[gap>=20]",
        "dba_b3fd_dev_tar1e-4", "dba_agedb_30_acc", "agedb_30_acc", "edge_precision"]
for f in sorted(glob.glob(f"{D}/*/result.json")):
    r = json.load(open(f)); t = f.split("/")[-2]; bb, pool, cfg = t.split("_")[1], "_".join(t.split("_")[2:-2]), t.split("_")[-2]
    if "frozen" in r:
        for k, v in r["frozen"].items():
            base[(bb, k)] = v
    for st in r["rounds"]:
        for k in KEYS:
            if k in st:
                rows[(bb, cfg, st["round"], k)].append(st[k])
out = {}
for (bb, cfg, rnd, k), v in sorted(rows.items()):
    b = base.get((bb, k)); m = float(np.mean(v)); sd = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
    out[f"{bb}|{cfg}|r{rnd}|{k}"] = dict(mean=round(m, 2), sd=round(sd, 2), n=len(v), frozen=None if b is None else round(b, 2), diff=None if b is None else round(m - b, 2))
    print(f"{bb:6s} {cfg:8s} r{rnd} {k:32s} {m:7.2f} +/- {sd:5.2f} (n={len(v)})  frozen {b if b is None else round(b, 2)}  diff {None if b is None else round(m - b, 2)}")
json.dump(out, open(f"{D}/../gate2.json", "w"), indent=1)
best = max(((v["diff"], k) for k, v in out.items() if k.endswith("|dba_b3fd_dev_rank1_gap>=20") and v["diff"] is not None), default=(None, None))
print("GATE", "PASS" if best[0] is not None and best[0] >= 2 else "FAIL", best)
