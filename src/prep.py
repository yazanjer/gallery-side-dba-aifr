"""Gate 0 data step: aligned 112x112 crops of every image Study 3 trains or evaluates on.

Alignment is the Study 1 P0 pipeline (pilot/p0_embed.py: GPU RetinaFace from facexlib, five landmarks, ArcFace
template; FG-NET falls back to its annotated points), applied to the Study 1 manifests, so that crops and cached
frozen embeddings correspond row by row. A sanity check re-embeds crops with the frozen ArcFace IR101 and compares
with the cached Study 1 embedding (cosine quantiles).

Crops live in /work/crops and in a private Hugging Face dataset used as a cache between machines
(<hf user>/aifr-lora-crops). Face images are never committed to git or released; the cache is deleted at the end
of the project.

usage: python src/prep.py align|push|pull|check
"""
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.environ.get("HARNESS", "harness") + "/src"); sys.path.insert(0, os.environ.get("HARNESS", "harness") + "/pilot"); sys.path.insert(0, os.path.dirname(__file__))
import common as K  # noqa: E402

OUT = os.environ.get("OUT", "/tmp")
_SP = f"{OUT}/prep_summary.json"
S = json.load(open(_SP)) if os.path.exists(_SP) else {}  # steps add to one summary
os.makedirs(K.C, exist_ok=True)


def dump():
    json.dump(S, open(f"{OUT}/prep_summary.json", "w"), indent=1, default=str)


def remap(p):
    for key in ("/b3fd/", "/cacd/raw/", "/cacdvs/", "/fgnet/"):
        if key in p:
            return f"{K.W}{key}{p.split(key, 1)[1]}"
    return p


def align():
    import p0_embed as P
    for ds, (df, idx) in K.rows_needed().items():
        if os.path.exists(f"{K.C}/{ds}_idx.npy"):
            S[f"{ds}_skipped"] = "exists"; continue
        t = time.time(); sub = df.iloc[idx].copy(); sub["path"] = sub.path.map(remap)
        if ds == "fgnet":
            sub["pts"] = sub.pts.fillna("").astype(str).map(remap); cr, ok = P.fg_align(sub)
        else:
            cr, ok = P.align_paths(sub.path.tolist(), ds)
        np.save(f"{K.C}/{ds}.npy", cr); np.save(f"{K.C}/{ds}_idx.npy", idx)
        S[ds] = dict(n=len(idx), sec=round(time.time() - t), unreadable=int((ok == -1).sum()),
                     same_status_as_study1=float((ok == sub.aligned.values).mean()) if "aligned" in sub else None)
        dump()
    base = f"{K.W}/lfwfam/val"
    for name in K.LFWFAM:
        f = f"{base}/{name}_ann.txt"
        if not os.path.exists(f):
            S[f"{name}_missing"] = True; continue
        ann = [l.split() for l in open(f) if l.strip()]
        if ann[0][0] in ("0", "1"):
            lab = np.array([int(a[0]) for a in ann]); p1 = [a[1] for a in ann]; p2 = [a[2] for a in ann]
        else:
            lab = np.array([int(a[2]) for a in ann]); p1 = [a[0] for a in ann]; p2 = [a[1] for a in ann]

        def rd(p):
            q = p if os.path.isabs(p) else os.path.join(base, p)
            if not os.path.exists(q):
                q = os.path.join(base, f"{name}_112x112", os.path.basename(p))
            return cv2.imread(q)
        x = np.stack([rd(p) for p in p1 + p2]); np.savez(f"{K.C}/lfwfam_{name}.npz", x=x, lab=lab)
        S[name] = dict(pairs=len(lab), pos=int(lab.sum())); dump()


def check():
    """Frozen ArcFace on the stored crops vs the cached Study 1 embeddings."""
    from aifr import backbone
    m = backbone.load(repo=K.BB["ir101"][1])
    for ds in ("b3fd", "cacd", "cacdvs", "fgnet"):
        x, idx = K.crops(ds); sel = np.arange(min(3000, len(idx)))
        o, f = backbone.embed(m, np.asarray(x[sel])); a = K.nrm(o + f)
        co, cf = K.cached(ds, "ir101"); b = K.nrm(co[idx[sel]] + cf[idx[sel]])
        c = np.sum(a * b, 1); S[f"check_{ds}_cos_q0_q01_q50"] = [float(np.quantile(c, q)) for q in (0, .01, .5)]
    for name in ("agedb_30", "calfw"):
        x, _ = K.lfwfam(name); o, f = backbone.embed(m, x); a = K.nrm(o + f)
        b = np.load(f"{K.E}/lfwfam_{name}.npz")["x"]; c = np.sum(a * b, 1)
        S[f"check_{name}_cos_q0_q50"] = [float(np.quantile(c, q)) for q in (0, .5)]
    dump()


def hf():
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"]); return api, f"{api.whoami()['name']}/aifr-lora-crops"


def push():
    api, repo = hf(); api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_large_folder(repo_id=repo, repo_type="dataset", folder_path=K.C, private=True)
    S["pushed"] = repo; dump()


def pull():
    from huggingface_hub import snapshot_download
    api, repo = hf()
    snapshot_download(repo, repo_type="dataset", local_dir=K.C, token=os.environ["HF_TOKEN"], max_workers=16)
    S["pulled"] = sorted(os.listdir(K.C)); dump()


if __name__ == "__main__":
    for step in sys.argv[1].split(","):
        S[f"{step}_start"] = time.strftime("%H:%M:%S"); dump()
        globals()[step]()
