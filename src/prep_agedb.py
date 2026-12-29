"""Round 2b (child-rich training): AgeDB crops, frozen embeddings, identity overlap and the AgeDB train/dev split.

Steps (no test score is computed here):
 1. parse <imgid>_<Name>_<age>_<gender>.jpg under the AgeDB root; Study 1 alignment (GPU RetinaFace, five points,
    ArcFace template; centre-crop fallback) -> /work/crops/agedb.npy, agedb_idx.npy;
 2. frozen (orig, flip) embeddings for both backbones -> /work/emb/agedb{suffix}.npz (preservation targets);
 3. identity overlap, by normalised name OR identity-centroid cosine >= THR under the frozen ArcFace IR101
    (centroid = mean of normalised orig+flip embeddings):
      AgeDB vs LAG and vs B3FD-dev identities -> AgeDB identity excluded;
      B3FD-train vs LAG identities -> B3FD row excluded from round-2b training (/work/emb/b3fd_lagx.npy);
      AgeDB vs B3FD-train -> the AgeDB identity takes the B3FD label (one class per person);
      LAG identities matched by any training identity -> /work/emb/lag_clean.npy marks the clean LAG subset;
 4. AgeDB dev split: 25 % of the identities that have both a child image (age < 18) and an adult image (age >= 25),
    seed 0; every other non-excluded identity is training data.
Outputs /work/emb/agedb.csv (path, name, age, gender, aligned, split, train_name, cos_lag, cos_b3dev, cos_b3tr) and
$OUT/agedb_prep.json. Images are never committed or released.
usage: python src/prep_agedb.py <agedb root>
"""
import json, os, re, sys, time
import numpy as np, pandas as pd

sys.path.insert(0, os.environ.get("HARNESS", "harness") + "/pilot"); sys.path.insert(0, os.environ.get("HARNESS", "harness") + "/src")
sys.path.insert(0, os.path.dirname(__file__))
import common as K  # noqa: E402

ROOT = sys.argv[1]; OUT = os.environ.get("OUT", "/tmp"); THR = float(os.environ.get("OVL_THR", "0.5"))
PAT = re.compile(r"^(\d+)_(.+?)_(\d{1,3})_([mfMF])\.(jpg|jpeg|png)$")
S = {"thr": THR}; t0 = time.time()
dump = lambda: json.dump(S, open(f"{OUT}/agedb_prep.json", "w"), indent=1, default=str)  # noqa: E731
norm = lambda s: re.sub(r"[^a-z]", "", str(s).lower())  # noqa: E731

rows, seen = [], set()
for r, _, fs in os.walk(ROOT):
    for f in sorted(fs):
        m = PAT.match(f)
        if m and m.group(1) not in seen:  # one copy per AgeDB image id (mirrors sometimes hold duplicates)
            seen.add(m.group(1)); rows.append(dict(path=os.path.join(r, f), imgid=int(m.group(1)), name=m.group(2), age=int(m.group(3)), gender=m.group(4).lower()))
df = pd.DataFrame(rows).sort_values("imgid").reset_index(drop=True)
S |= dict(images=len(df), identities=int(df.name.nunique()), age_lt13=int((df.age < 13).sum()), age_lt18=int((df.age < 18).sum()),
          ids_with_child=int(df[df.age < 18].name.nunique())); dump()

if not os.path.exists(f"{K.C}/agedb.npy"):
    import p0_embed as P
    cr, ok = P.align_paths(df.path.tolist(), "agedb"); os.makedirs(K.W, exist_ok=True); np.save(f"{K.W}/agedb_ok.npy", ok)
    np.save(f"{K.C}/agedb.npy", cr); np.save(f"{K.C}/agedb_idx.npy", np.arange(len(df)))
cr = np.load(f"{K.C}/agedb.npy"); ok = np.load(f"{K.W}/agedb_ok.npy") if os.path.exists(f"{K.W}/agedb_ok.npy") else np.ones(len(df), np.int8)
df["aligned"] = ok; S["aligned_frac"] = float((ok == 1).mean()); S["align_sec"] = round(time.time() - t0); dump()

from aifr import backbone  # noqa: E402
E = {}
for bb in ("ir101", "ir50"):
    f = f"{K.E}/agedb{K.suffix(bb)}.npz"
    if not os.path.exists(f):
        m = backbone.load(repo=K.BB[bb][1]); o, fl = backbone.embed(m, cr); np.savez(f, orig=o.astype(np.float16), flip=fl.astype(np.float16)); del m
    z = np.load(f); E[bb] = K.nrm(z["orig"].astype(np.float32) + z["flip"].astype(np.float32))
a = E["ir101"]


def cents(x, names):
    u, inv = np.unique(names, return_inverse=True); c = np.zeros((len(u), x.shape[1]), np.float32); np.add.at(c, inv, x); return u, K.nrm(c)


# reference identities
b = pd.read_csv(f"{K.E}/b3fd.csv"); tr, dv = K.b3fd_masks(b); bo, bf = K.cached("b3fd", "ir101"); bx = K.nrm(bo + bf)
lag = pd.read_csv(f"{K.E}/lag.csv"); lx_c, _ = K.crops("lag")
m = backbone.load(repo=K.BB["ir101"][1]); lo, lf = backbone.embed(m, np.asarray(lx_c)); lx = K.nrm(lo + lf); del m
ua, ca = cents(a, df.name.values); ul, cl = cents(lx, lag.name.values)
ut, ct = cents(bx[tr], b.name.values[tr]); ud, cd = cents(bx[dv], b.name.values[dv])
nl, nt, nd = {norm(x) for x in ul}, {norm(x): x for x in ut}, {norm(x) for x in ud}
S["lag_names_look_textual"] = float(np.mean([bool(re.search("[a-zA-Z]{3}", str(x))) for x in ul]))

A_l = (ca @ cl.T).max(1); A_d = (ca @ cd.T).max(1); A_t = ca @ ct.T; A_tm, A_ti = A_t.max(1), A_t.argmax(1)
excl = (A_l >= THR) | (A_d >= THR) | np.array([norm(x) in (nl | nd) - {''} for x in ua])
merge = {}
for i, x in enumerate(ua):
    if excl[i]:
        continue
    if norm(x) in nt:
        merge[x] = nt[norm(x)]
    elif A_tm[i] >= THR:
        merge[x] = ut[A_ti[i]]
S |= dict(agedb_ids_excluded=int(excl.sum()), agedb_ids_excl_lag=int((A_l >= THR).sum()), agedb_ids_excl_b3dev=int((A_d >= THR).sum()),
          agedb_ids_merged_b3tr=len(merge), cos_q_agedb_lag=[float(np.quantile(A_l, q)) for q in (.5, .9, .99)])

# B3FD-train identities that are LAG identities
B_l = (ct @ cl.T).max(1); bad_t = set(ut[(B_l >= THR) | np.array([norm(x) in nl - {''} for x in ut])])
np.save(f"{K.E}/b3fd_lagx.npy", b.name.isin(bad_t).values & tr)
S |= dict(b3tr_ids_excl_lag=len(bad_t), b3tr_imgs_excl_lag=int((b.name.isin(bad_t).values & tr).sum()))

# clean LAG subset: identities that match no training identity of round 1 (B3FD-train) or round 2b (AgeDB)
L_any = np.maximum((cl @ ct.T).max(1), (cl @ ca.T).max(1)); trn = {norm(y) for y in ut} | {norm(y) for y in ua}
ul_bad = set(ul[(L_any >= THR) | np.array([bool(norm(x)) and norm(x) in trn for x in ul])])
np.save(f"{K.E}/lag_clean.npy", ~lag.name.isin(ul_bad).values)
S |= dict(lag_ids_clean=int(len(ul) - len(ul_bad)), lag_imgs_clean=int((~lag.name.isin(ul_bad)).sum()))

# AgeDB dev split
keep = df.name.map(dict(zip(ua, ~excl))).values
g = df[keep].groupby("name").age.agg(["min", "max"]); both = g.index[(g["min"] < 18) & (g["max"] >= 25)].values
rng = np.random.default_rng(0); dev_ids = set(rng.choice(np.sort(both), int(round(0.25 * len(both))), replace=False))
df["split"] = np.where(~keep, "excl", np.where(df.name.isin(dev_ids), "dev", "train"))
df["train_name"] = [merge.get(n, "agedb:" + n) for n in df.name]
cmap = lambda A: dict(zip(ua, A))  # noqa: E731
df["cos_lag"] = df.name.map(cmap(A_l)); df["cos_b3dev"] = df.name.map(cmap(A_d)); df["cos_b3tr"] = df.name.map(cmap(A_tm))
df.drop(columns="path").to_csv(f"{K.E}/agedb.csv", index=False)
for sp in ("train", "dev"):
    d = df[df.split == sp]; S[sp] = dict(images=len(d), ids=int(d.name.nunique()), child_imgs=int((d.age < 18).sum()), ids_with_child=int(d[d.age < 18].name.nunique()))
S["sec"] = round(time.time() - t0); dump(); print("AGEDB_PREP", json.dumps(S), flush=True)
