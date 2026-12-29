"""Synthetic manifests, cached embeddings and crops in $AIFR_WORK, matching the Study 1 file layout (smoke test only)."""
import os
import sys

import numpy as np
import pandas as pd

W = os.environ["AIFR_WORK"]; os.makedirs(f"{W}/emb", exist_ok=True); os.makedirs(f"{W}/crops", exist_ok=True)
rng = np.random.default_rng(0)


def corpus(n_ids, per, extra=None):
    rows = []
    for i in range(n_ids):
        a0 = rng.integers(5, 50)
        for j in range(per):
            rows.append(dict(path=f"/work/data/x/{i}_{j}.jpg", name=f"p{i}", age=int(a0 + rng.integers(0, 30)), aligned=1))
    df = pd.DataFrame(rows)
    for k, v in (extra or {}).items():
        df[k] = v
    return df


for bbs in ("", "__adaface_ir50_casia"):
    pass
b3 = corpus(60, 6, {"excluded": 0}); b3.loc[b3.name == "p0", "excluded"] = 1
cacd = corpus(30, 5); vs = corpus(10, 4, {"match_cos": 0.99}); fg = corpus(8, 5, {"pts": ""})
for ds, df in (("b3fd", b3), ("cacd", cacd), ("cacdvs", vs), ("fgnet", fg)):
    df.to_csv(f"{W}/emb/{ds}.csv", index=False)
    for suf in ("", "__adaface_ir50_casia"):
        np.savez(f"{W}/emb/{ds}{suf}.npz", orig=rng.normal(size=(len(df), 512)).astype(np.float16), flip=rng.normal(size=(len(df), 512)).astype(np.float16))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import common as K  # noqa: E402
for ds, (df, idx) in K.rows_needed().items():
    np.save(f"{W}/crops/{ds}.npy", rng.integers(0, 255, size=(len(idx), 112, 112, 3), dtype=np.uint8)); np.save(f"{W}/crops/{ds}_idx.npy", idx)
for name in K.LFWFAM:
    n = 40; np.savez(f"{W}/crops/lfwfam_{name}.npz", x=rng.integers(0, 255, size=(2 * n, 112, 112, 3), dtype=np.uint8), lab=np.r_[np.ones(n // 2), np.zeros(n // 2)].astype(int))
print("smoke data ok", {ds: len(i) for ds, (_, i) in K.rows_needed().items()})
