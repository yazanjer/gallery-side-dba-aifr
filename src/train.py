"""Study 3: adapt a face-recognition backbone (LoRA / last layers / full) and measure what it buys.

Objective (terms switched on by --loss):
  id    CosFace margin softmax (s = 64, m = 0.35) over B3FD-train identities; class weights initialised to the
        identity centroids of the cached frozen embeddings, so training starts from the released model's geometry;
  age   age-gap contrastive term: over same-identity pairs in the batch, mean of w_ij (1 - cos), w_ij = min(gap, 40) / 20,
        so that pairs far apart in age are pulled together harder;
  pres  preservation: 1 - cos to the cached frozen embedding of the same image and flip state (no teacher pass).
Batches hold P identities x K images, the K images spread over the identity's age range.

Outputs ($RUN_DIR): config.json, history.csv, info.json, dev.json (dev measures, also after DBA), adapter.pt
(trainable parameters only), test embeddings (CACD-VS, FG-NET; never scored here).

usage: python src/train.py --bb ir50 --method lora --loss id+age+pres --seed 0 [--epochs 3] [--max_steps N] [--eval dev|none]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.environ.get("HARNESS", "harness") + "/src"); sys.path.insert(0, os.path.dirname(__file__))
import common as K  # noqa: E402
import evaluate as EV  # noqa: E402
import lora  # noqa: E402

LR = {"lora": 5e-4, "last": 1e-4, "full": 3e-5, "frozen": 0.0}


def args_():
    a = argparse.ArgumentParser()
    a.add_argument("--bb", default="ir50"); a.add_argument("--method", default="lora")
    a.add_argument("--frac", type=float, default=0.5); a.add_argument("--r", type=int, default=8)
    a.add_argument("--alpha", type=float, default=16.0); a.add_argument("--loss", default="id+age+pres")
    a.add_argument("--w_age", type=float, default=1.0); a.add_argument("--w_pres", type=float, default=1.0)
    a.add_argument("--seed", type=int, default=0); a.add_argument("--epochs", type=float, default=3.0)
    a.add_argument("--P", type=int, default=32); a.add_argument("--K", type=int, default=4)
    a.add_argument("--lr", type=float, default=None); a.add_argument("--head_lr", type=float, default=1e-3)
    a.add_argument("--max_steps", type=int, default=0); a.add_argument("--eval", default="dev")
    a.add_argument("--test_emb", type=int, default=1); a.add_argument("--tag", default="")
    a.add_argument("--smoke", type=int, default=0)
    # round 2b (child-rich): add AgeDB-train, up-weight identities with a child image, drop LAG identities
    a.add_argument("--data", default="b3fd"); a.add_argument("--young_w", type=float, default=0.0)
    a.add_argument("--lagx", type=int, default=0)
    # round 3 direction B: distil DBA (k --dba_k over the training pool, frozen embeddings) into the network
    a.add_argument("--w_dbad", type=float, default=1.0); a.add_argument("--dba_k", type=int, default=5)
    return a.parse_args()


class Sampler:
    def __init__(self, ids, ages, P, Kk, rng, young_w=0.0):
        self.rng, self.P, self.K = rng, P, Kk
        order = np.lexsort((ages, ids)); cuts = np.flatnonzero(np.diff(ids[order])) + 1
        self.groups = [g for g in np.split(order, cuts) if len(g) >= 2]  # each sorted by age
        w = np.array([1.0 + young_w * float(ages[g[0]] < 18) for g in self.groups]); self.p = None if young_w == 0 else w / w.sum()

    def batch(self):
        out = []
        for gi in self.rng.choice(len(self.groups), self.P, replace=False, p=self.p):
            g = self.groups[gi]
            if len(g) <= self.K:
                pick = self.rng.choice(g, self.K, replace=True)
            else:  # one image from each of K age-ordered segments
                edges = np.linspace(0, len(g), self.K + 1).astype(int)
                pick = [g[self.rng.integers(edges[k], max(edges[k] + 1, edges[k + 1]))] for k in range(self.K)]
            out += list(pick)
        return np.array(out)


def to_tensor(bgr, dev):
    x = torch.from_numpy(np.ascontiguousarray(bgr[..., ::-1])).to(dev, non_blocking=True)
    return x.permute(0, 3, 1, 2).float().div(255).sub(0.5).div(0.5).contiguous()


def fwd(model, x):
    y = model(x)
    return y[0] if isinstance(y, (tuple, list)) else y


@torch.no_grad()
def embed(model, crops, dev, bs=256):
    out = []
    for i in range(0, len(crops), bs):
        x = to_tensor(np.asarray(crops[i:i + bs]), dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            e = fwd(model, x).float() + fwd(model, torch.flip(x, dims=[3])).float()
        out.append(F.normalize(e, dim=1).cpu().numpy())
    return np.concatenate(out)


def load_model(bb, dev):
    if os.environ.get("SMOKE_MODEL"):
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pilot"))
        import smoke_model
        return smoke_model.Tiny().to(dev).eval()
    from aifr import backbone
    return backbone.load(dev, repo=K.BB[bb][1])


def main():
    a = args_(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    run = a.tag or f"{a.bb}-{a.method}-{a.loss.replace('+', '_')}-s{a.seed}"
    RD = os.environ.get("RUN_DIR", f"{K.WK}/runs/{run}"); os.makedirs(RD, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed); rng = np.random.default_rng(a.seed)
    cfg = vars(a) | {"run": run, "lr_eff": a.lr if a.lr is not None else LR[a.method]}
    json.dump(cfg, open(f"{RD}/config.json", "w"), indent=1)

    import pandas as pd
    df = pd.read_csv(f"{K.E}/b3fd.csv"); tr, dv = K.b3fd_masks(df)
    X, idx = K.crops("b3fd"); pos = {r: i for i, r in enumerate(idx)}
    tr_fit = tr & ~np.load(f"{K.E}/b3fd_lagx.npy") if a.lagx else tr
    tr_rows = np.where(tr_fit)[0]; tr_rows = tr_rows[[r in pos for r in tr_rows]]
    tnames = df.name.values[tr_rows]; ages = df.age.values[tr_rows].astype(np.float32)
    co, cf = K.cached("b3fd", a.bb); T_o = K.nrm(co[tr_rows]); T_f = K.nrm(cf[tr_rows])
    crop_pos = np.array([pos[r] for r in tr_rows])
    if "agedb" in a.data:  # AgeDB-train appended; one crop array in memory
        ad = pd.read_csv(f"{K.E}/agedb.csv"); ar = np.where(ad.split.values == "train")[0]
        za = np.load(f"{K.E}/agedb{K.suffix(a.bb)}.npz"); ax, _ = K.crops("agedb")
        X = np.concatenate([np.asarray(X), np.asarray(ax)]); off = len(idx)
        tnames = np.concatenate([tnames, ad.train_name.values[ar]]); ages = np.concatenate([ages, ad.age.values[ar].astype(np.float32)])
        T_o = np.concatenate([T_o, K.nrm(za["orig"][ar].astype(np.float32))]); T_f = np.concatenate([T_f, K.nrm(za["flip"][ar].astype(np.float32))])
        crop_pos = np.concatenate([crop_pos, off + ar])
    names, lab = np.unique(tnames, return_inverse=True)
    cent = np.zeros((len(names), T_o.shape[1]), np.float32); np.add.at(cent, lab, K.nrm(T_o + T_f)); cent = K.nrm(cent)

    model = load_model(a.bb, dev); info = lora.apply(model, a.method, a.frac, a.r, a.alpha)
    info |= {"n_train_images": int(len(crop_pos)), "n_train_ids": int(len(names)), "n_child_images": int((ages < 18).sum())}
    head = torch.nn.Parameter(torch.from_numpy(cent).to(dev))
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": [head], "lr": a.head_lr, "weight_decay": 0.0}]
    if params:
        groups.append({"params": params, "lr": cfg["lr_eff"], "weight_decay": 0.0 if a.method == "lora" else 5e-4})
    opt = torch.optim.AdamW(groups)
    bsz = a.P * a.K
    steps = a.max_steps or max(1, int(a.epochs * len(crop_pos) / bsz))
    warm = min(100, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, warm)) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    samp = Sampler(lab, ages, a.P, a.K, rng, a.young_w); use = set(a.loss.split("+"))
    if "dbad" in use:  # teacher: DBA-refined frozen embedding of each training image (labels and ages unused)
        T_dba = EV.dba(K.nrm(T_o + T_f), a.dba_k).astype(np.float32); info["dbad_teacher_cos_to_frozen"] = float(np.mean(np.sum(T_dba * K.nrm(T_o + T_f), 1)))
    hist = open(f"{RD}/history.csv", "w"); hist.write("step,loss,id,age,pres,sec_per_step,lr\n")
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time(); tl = t0
    for step in range(steps if a.method != "frozen" else 0):
        b = samp.batch(); flip = rng.random(len(b)) < 0.5
        x = to_tensor(np.asarray(X[crop_pos[b]]), dev)
        fl = torch.from_numpy(flip).to(dev); x = torch.where(fl[:, None, None, None], torch.flip(x, dims=[3]), x)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            e = F.normalize(fwd(model, x).float(), dim=1)
        y = torch.from_numpy(lab[b]).to(dev); terms = {}
        if "id" in use:
            cos = e @ F.normalize(head, dim=1).T
            terms["id"] = F.cross_entropy(64.0 * (cos - 0.35 * F.one_hot(y, cos.shape[1])), y)
        if "age" in use:
            ag = torch.from_numpy(ages[b]).to(dev)
            same = (y[:, None] == y[None, :]) & torch.triu(torch.ones(len(b), len(b), dtype=torch.bool, device=dev), 1)
            w = ((ag[:, None] - ag[None, :]).abs().clamp(max=40) / 20) * same
            terms["age"] = a.w_age * (w * (1 - e @ e.T)).sum() / w.sum().clamp(min=1e-6)
        if "pres" in use:
            t = np.where(flip[:, None], T_f[b], T_o[b])
            terms["pres"] = a.w_pres * (1 - (e * torch.from_numpy(t).to(dev)).sum(1)).mean()
        if "dbad" in use:
            terms["dbad"] = a.w_dbad * (1 - (e * torch.from_numpy(T_dba[b]).to(dev)).sum(1)).mean()
        loss = sum(terms.values())
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        if step % 20 == 0 or step == steps - 1:
            now = time.time(); sps = (now - tl) / (20 if step else 1); tl = now
            hist.write(f"{step},{loss.item():.5f},{terms.get('id', torch.zeros(())).item():.5f},{terms.get('age', torch.zeros(())).item():.5f},"
                       f"{terms.get('pres', torch.zeros(())).item():.5f},{sps:.4f},{sched.get_last_lr()[-1]:.2e}\n"); hist.flush()
    info["train_sec"] = round(time.time() - t0, 1); info["steps"] = steps if a.method != "frozen" else 0
    info["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None
    json.dump(info, open(f"{RD}/info.json", "w"), indent=1)
    if a.method != "frozen":
        torch.save(lora.trainable_state(model), f"{RD}/adapter.pt")
    if a.eval == "dev":
        t1 = time.time(); emb, meta = {}, {}
        dmask = dv & np.isin(np.arange(len(df)), idx); rows = np.where(dmask)[0]
        emb["b3fd_dev"] = embed(model, X[np.array([pos[r] for r in rows])], dev)
        meta["b3fd_dev"] = (df.name.values[rows], df.age.values[rows].astype(np.float32))
        cdf = pd.read_csv(f"{K.E}/cacd.csv"); cx, cidx = K.crops("cacd")
        emb["cacd_dev"] = embed(model, cx, dev); meta["cacd_dev"] = (cdf.name.values[cidx], cdf.age.values[cidx].astype(np.float32))
        for name in K.LFWFAM:
            if os.path.exists(f"{K.C}/lfwfam_{name}.npz"):
                lx, ll = K.lfwfam(name); emb[name] = embed(model, lx, dev); meta[name] = ll
        r = EV.dev_metrics(emb, meta); r["eval_sec"] = round(time.time() - t1, 1)
        json.dump(r, open(f"{RD}/dev.json", "w"), indent=1)
    if a.test_emb and os.path.exists(f"{K.C}/cacdvs.npy"):
        ZD = os.environ.get("ZEN_DIR", f"{K.WK}/zen/{run}"); os.makedirs(ZD, exist_ok=True)
        for ds in ("cacdvs", "fgnet"):
            x, _ = K.crops(ds); np.save(f"{ZD}/test_{ds}.npy", embed(model, x, dev).astype(np.float16))
    print("RUN_DONE", run, json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
