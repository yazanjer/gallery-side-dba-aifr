"""Round 2: pool-adaptive LoRA (PA-LoRA). Unsupervised adaptation of a face backbone to an unlabelled image pool.

DBA already assumes that the images of the evaluation pool are available, without labels, at comparison time.
PA-LoRA uses the same pool, and nothing else, to adapt the backbone:
  for round = 1..R:
    x  = flip-averaged embeddings of the pool under the current model
    z  = DBA(x) (k = 5), or x itself when --graph plain
    E  = mutual k-nearest-neighbour pairs of z (i in kNN(j) and j in kNN(i)), the pseudo-positive pairs
    train LoRA (r 8, all Conv/Linear layers) for --steps steps on
      L = InfoNCE(anchor, sampled mutual neighbour; other batch images as negatives, kNN pairs masked, t = 0.05)
          + w_pres * (1 - cos(e, frozen embedding of the same image and flip state))
The pool's identity and age labels are never read during adaptation; they are used only to score development pools.

Development pools (scored here): b3fd_dev (all-pairs TAR and cross-age rank-1, Study 1 protocol), agedb_30, calfw
(10-fold pair protocol). Test pools (fgnet, cacdvs, lag): embeddings are only stored; they are scored once after the
design freeze by src/test_eval2.py.

usage: python src/pool_adapt.py --bb ir50 --pool b3fd_dev --seed 0 [--k 5] [--graph dba|plain] [--rounds 3]
       [--steps 150] [--lr 5e-4] [--w_pres 1.0] [--tag name]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
import common as K  # noqa: E402
import evaluate as EV  # noqa: E402
import lora  # noqa: E402
from train import embed, fwd, load_model, to_tensor  # noqa: E402

DEV_POOLS = ("b3fd_dev", "agedb_30", "calfw")


def args_():
    a = argparse.ArgumentParser()
    a.add_argument("--bb", default="ir50"); a.add_argument("--pool", default="b3fd_dev"); a.add_argument("--seed", type=int, default=0)
    a.add_argument("--k", type=int, default=5); a.add_argument("--graph", default="dba", choices=["dba", "plain"])
    a.add_argument("--rounds", type=int, default=3); a.add_argument("--steps", type=int, default=150)
    a.add_argument("--bsz", type=int, default=128); a.add_argument("--lr", type=float, default=5e-4)
    a.add_argument("--r", type=int, default=8); a.add_argument("--alpha", type=float, default=16.0)
    a.add_argument("--frac", type=float, default=1.0); a.add_argument("--w_pres", type=float, default=1.0)
    a.add_argument("--temp", type=float, default=0.05); a.add_argument("--thr_q", type=float, default=0.0); a.add_argument("--tag", default=None)
    return a.parse_args()


def load_pool(name):
    """(crops, meta) for a pool. meta: (ids, ages) for corpora, pair labels for pair sets, None for test pools."""
    import pandas as pd
    if name == "b3fd_dev":
        df = pd.read_csv(f"{K.E}/b3fd.csv"); _, dv = K.b3fd_masks(df); X, idx = K.crops("b3fd")
        keep = np.where(dv[idx])[0]
        return X[keep], (df.name.values[idx[keep]], df.age.values[idx[keep]].astype(np.float32))
    if name in ("agedb_30", "calfw", "lfw"):
        x, lab = K.lfwfam(name); return x, lab
    X, _ = K.crops(name); return X, None


@torch.no_grad()
def embed_sep(model, crops, dev, bs=256):
    """Unit-norm embeddings of the original and the flipped image, separately (preservation targets)."""
    o, f = [], []
    for i in range(0, len(crops), bs):
        x = to_tensor(np.asarray(crops[i:i + bs]), dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            o.append(F.normalize(fwd(model, x).float(), dim=1).cpu()); f.append(F.normalize(fwd(model, torch.flip(x, dims=[3])).float(), dim=1).cpu())
    return torch.cat(o), torch.cat(f)


@torch.no_grad()
def mutual_knn(z, k, dev, thr_q=0.0, rng=None):
    """Mutual kNN pairs of z. With thr_q > 0, a pair is kept only if its cosine exceeds the (1 - thr_q) quantile of
    the cosines of random pool pairs, which are almost all pairs of different people (a label-free impostor proxy)."""
    Z = torch.from_numpy(np.ascontiguousarray(z, dtype=np.float32)).to(dev); n = len(Z)
    thr = -2.0
    if thr_q > 0:
        rng = rng or np.random.default_rng(0); m = 400000
        a_ = torch.from_numpy(rng.integers(0, n, m)).to(dev); b_ = torch.from_numpy(rng.integers(0, n, m)).to(dev)
        keep = a_ != b_; sims = (Z[a_[keep]] * Z[b_[keep]]).sum(1)
        thr = float(torch.quantile(sims.float().cpu(), 1 - thr_q))
    I = torch.empty(n, k, dtype=torch.long, device=dev)
    for s0 in range(0, n, 4096):
        S = Z[s0:s0 + 4096] @ Z.T; r = torch.arange(s0, min(s0 + 4096, n), device=dev)
        S[torch.arange(len(r), device=dev), r] = -2; I[s0:s0 + 4096] = S.topk(k, dim=1).indices
    In = I.cpu().numpy(); nb = [set(row) for row in In]
    Zc = Z.cpu()
    nbrs = [[j for j in In[i] if i in nb[j] and (thr <= -2 or float(Zc[i] @ Zc[j]) >= thr)] for i in range(n)]
    return nbrs, In, thr


def score(x, meta, name):
    r = {}
    for tag, xx in (("", x), ("dba_", EV.dba(x))):
        if name == "b3fd_dev":
            ids, ages = meta; r.update(EV.corpus(xx, ids, ages, f"{tag}{name}_"))
        else:
            r.update(EV.pairs(xx, meta, f"{tag}{name}_"))
    return r


def main():
    a = args_(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    run = a.tag or f"pa-{a.bb}-{a.pool}-{a.graph}k{a.k}q{a.thr_q}-s{a.seed}"
    RD = os.environ.get("RUN_DIR", f"{K.WK}/runs2/{run}"); os.makedirs(RD, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed); rng = np.random.default_rng(a.seed)
    json.dump(vars(a) | {"run": run}, open(f"{RD}/config.json", "w"), indent=1)
    X, meta = load_pool(a.pool)
    # pair sets repeat images across pairs: adapt on the unique images (a duplicate would be a trivial positive)
    import hashlib
    keys = [hashlib.md5(np.ascontiguousarray(X[i]).tobytes()).hexdigest() for i in range(len(X))]
    _, first, inv = np.unique(keys, return_index=True, return_inverse=True)
    Xfull = X; X = np.asarray(X[np.sort(first)]) if len(first) < len(Xfull) else X
    if len(first) < len(Xfull):
        order = np.argsort(first); rank = np.empty_like(order); rank[order] = np.arange(len(order)); inv = rank[inv]
    else:
        inv = np.arange(len(Xfull))
    n = len(X)
    model = load_model(a.bb, dev); info = lora.apply(model, "lora", a.frac, a.r, a.alpha); model.eval()
    T_o, T_f = embed_sep(model, X, dev)  # B = 0 at start: frozen targets
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total = a.rounds * a.steps; warm = min(50, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * 0.5 * (1 + np.cos(np.pi * min(s, total) / total)))
    res = {"info": info | {"n_pool": int(n), "n_pool_rows": int(len(Xfull))}, "rounds": []}; hist = open(f"{RD}/history.csv", "w"); hist.write("round,step,loss,nce,pres,n_edges_nodes\n")
    t0 = time.time()
    x = embed(model, X, dev)
    if meta is not None:
        res["frozen"] = score(x[inv], meta, a.pool)
    for rnd in range(1, a.rounds + 1):
        z = EV.dba(x, 5) if a.graph == "dba" else x
        nbrs, In, thr = mutual_knn(z, a.k, dev, a.thr_q, rng); nodes = np.array([i for i in range(n) if nbrs[i]])
        stats = {"round": rnd, "edge_thr": thr, "nodes_with_mutual": int(len(nodes)), "edges": int(sum(len(v) for v in nbrs) // 2)}
        if meta is not None and a.pool == "b3fd_dev":  # pseudo-label precision, for the record only (never used)
            ids = np.asarray(meta[0]); ages = meta[1]; ok = [ids[i] == ids[j] for i in nodes for j in nbrs[i]]
            gp = [abs(ages[i] - ages[j]) for i in nodes for j in nbrs[i] if ids[i] == ids[j]]
            stats |= {"edge_precision": float(np.mean(ok)), "true_edge_gap_mean": float(np.mean(gp)) if gp else None,
                      "true_edges_gap>=20": int(np.sum(np.array(gp) >= 20)) if gp else 0}
        knn_t = torch.from_numpy(In)
        for st in range(a.steps if len(nodes) >= 8 else 0):
            anc = rng.choice(nodes, size=min(a.bsz, len(nodes)), replace=False)
            pos = np.array([nbrs[i][rng.integers(len(nbrs[i]))] for i in anc])
            idx = np.concatenate([anc, pos]); fl = rng.random(len(idx)) < 0.5
            xb = to_tensor(np.asarray(X[idx]), dev)
            flt = torch.from_numpy(fl).to(dev); xb = torch.where(flt[:, None, None, None], torch.flip(xb, dims=[3]), xb)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                e = F.normalize(fwd(model, xb).float(), dim=1)
            B = len(anc); S = e @ e.T / a.temp
            # mask self and known neighbours (likely same identity) among negatives
            idx_t = torch.from_numpy(idx); nb_mask = (knn_t[idx_t][:, None, :] == idx_t[None, :, None]).any(-1) | (idx_t[:, None] == idx_t[None, :])
            tgt = torch.cat([torch.arange(B, 2 * B), torch.arange(0, B)]).to(dev)
            nb_mask = nb_mask.to(dev); nb_mask[torch.arange(2 * B, device=dev), tgt] = False
            S = S.masked_fill(nb_mask, -1e4)
            nce = F.cross_entropy(S, tgt)
            tgt_emb = torch.where(torch.from_numpy(fl)[:, None], T_f[idx], T_o[idx]).to(dev)
            pres = (1 - (e * tgt_emb).sum(1)).mean()
            loss = nce + a.w_pres * pres
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if st % 25 == 0 or st == a.steps - 1:
                hist.write(f"{rnd},{st},{loss.item():.5f},{nce.item():.5f},{pres.item():.5f},{len(nodes)}\n"); hist.flush()
        x = embed(model, X, dev)
        if meta is not None:
            stats |= score(x[inv], meta, a.pool)
        res["rounds"].append(stats); json.dump(res, open(f"{RD}/result.json", "w"), indent=1)
        print("ROUND", rnd, json.dumps({k: v for k, v in stats.items() if "rank1" in k or "precision" in k or "acc" in k}), flush=True)
    res["sec"] = round(time.time() - t0, 1)
    json.dump(res, open(f"{RD}/result.json", "w"), indent=1)
    torch.save(lora.trainable_state(model), f"{RD}/adapter.pt")
    if meta is None:  # test pool: store embeddings for the single scoring after the freeze
        np.save(f"{RD}/emb.npy", x[inv].astype(np.float16))
    print("RUN_DONE", run, res["sec"], flush=True)


if __name__ == "__main__":
    main()
