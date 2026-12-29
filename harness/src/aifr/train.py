"""Training of the post-hoc module on stored frozen embeddings (CACD identities only)."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import losses
from .module import AgeInvModule, MarginHead


@dataclass
class Cfg:
    kind: str = "mlp"          # linear | mlp | split
    rank: int = 96
    age_dim: int = 32
    w_id: float = 1.0
    w_pres: float = 1.0
    indep: str = "none"        # none | linear | hsic
    w_indep: float = 1.0
    ordinal: bool = False
    w_ord: float = 0.1
    interval: bool = False
    w_int: float = 1.0
    int_alpha: float = 0.1
    epochs: int = 8
    lr: float = 2e-3
    P: int = 128               # identities per batch
    K: int = 4                 # images per identity
    margin: float = 0.3
    scale: float = 32.0
    seed: int = 0
    long_gap_sampling: bool = False  # bias K-sampling toward age-diverse images


AGE_BINS = np.arange(10, 70, 5)  # CORAL thresholds: age > 10, 15, ..., 65


def _groups(y):
    """Indices per class label, computed once (y: integer labels 0..C-1)."""
    order = np.argsort(y, kind="stable")
    cuts = np.flatnonzero(np.diff(y[order])) + 1
    return np.split(order, cuts)


def _batches(by, ages, P, K, rng, long_gap):
    order = rng.permutation(len(by))
    for s in range(0, len(order) - P + 1, P):
        sel = []
        for u in order[s:s + P]:
            idx = by[u]
            if long_gap and len(idx) > K:
                # pick the youngest and oldest, then fill at random
                a = ages[idx]
                pick = [idx[a.argmin()], idx[a.argmax()]]
                rest = rng.choice(np.setdiff1d(idx, pick), size=K - 2, replace=len(idx) - 2 < K - 2)
                sel += pick + list(rest)
            else:
                sel += list(rng.choice(idx, size=K, replace=len(idx) < K))
        yield np.array(sel)


def fit(cfg: Cfg, X: np.ndarray, ids: np.ndarray, ages: np.ndarray, device="cuda", log=None):
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    ids = np.asarray(ids, dtype=object); ages = np.asarray(ages)
    _, y = np.unique(ids, return_inverse=True)
    n_bins = len(AGE_BINS) + 1 if cfg.ordinal else 0
    mod = AgeInvModule(X.shape[1], cfg.rank, cfg.kind, cfg.age_dim, n_bins).to(device)
    head = MarginHead(X.shape[1], int(y.max()) + 1, cfg.scale, cfg.margin).to(device)
    # initialise class centres from frozen embeddings so that the identity term starts calibrated
    with torch.no_grad():
        Xt = torch.from_numpy(X)
        cent = torch.zeros(int(y.max()) + 1, X.shape[1]).index_add_(0, torch.from_numpy(y), Xt)
        head.W.copy_(F.normalize(cent, dim=1).to(device))
    opt = torch.optim.AdamW([{"params": mod.parameters(), "lr": cfg.lr},
                             {"params": head.parameters(), "lr": cfg.lr * 5}], weight_decay=1e-4)
    Xg = torch.from_numpy(X).to(device); yg = torch.from_numpy(y).to(device)
    ag = torch.from_numpy(ages.astype(np.float32)).to(device)
    abin = torch.from_numpy(np.digitize(ages, AGE_BINS)).to(device)
    groups = _groups(y)
    n_uni = len(groups)
    reps = max(1, len(ids) // (n_uni * cfg.K))  # one epoch ~ one pass over the images
    n_steps = cfg.epochs * reps * (n_uni // cfg.P)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[cfg.lr, cfg.lr * 5], total_steps=max(1, n_steps), pct_start=0.1)
    t0 = time.time(); step = 0; hist = []
    for ep in range(cfg.epochs * reps):
        for b in _batches(groups, ages, cfg.P, cfg.K, rng, cfg.long_gap_sampling):
            b = torch.from_numpy(b).to(device)
            z = Xg[b]; e, a = mod(z)
            L = {"id": cfg.w_id * head(e, yg[b]), "pres": cfg.w_pres * losses.preservation(e, z)}
            if cfg.indep != "none":
                age_feat = torch.stack([(ag[b] - 40) / 15, ((ag[b] - 40) / 15) ** 2], 1)
                en = F.normalize(e)
                L["indep"] = cfg.w_indep * (losses.hsic(en, age_feat) if cfg.indep == "hsic"
                                            else losses.linear_dependence(en, age_feat))
                if mod.split:
                    L["indep"] = L["indep"] + cfg.w_indep * (losses.hsic(en, a) if cfg.indep == "hsic"
                                                             else losses.linear_dependence(en, a))
            if cfg.ordinal:
                src = a if mod.split else (z - e)  # age evidence: age branch, or what the module removed
                L["ord"] = cfg.w_ord * losses.coral_loss(mod.ordinal_logits(src), abin[b], n_bins)
            if cfg.interval:
                L["int"] = cfg.w_int * losses.interval_alignment(e, yg[b], ag[b], cfg.int_alpha)
            loss = sum(L.values())
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); step += 1
            if step % 200 == 0:
                hist.append({k: round(float(v), 4) for k, v in L.items()})
    info = dict(cfg=asdict(cfg), deploy_params=mod.deploy_params(), train_sec=round(time.time() - t0, 1), steps=step, hist=hist[-3:])
    if log:
        log(info)
    return mod.eval(), info


@torch.no_grad()
def apply(mod, X: np.ndarray, device="cuda", bs=65536) -> np.ndarray:
    out = []
    for i in range(0, len(X), bs):
        e, _ = mod(torch.from_numpy(X[i:i + bs]).to(device))
        out.append(F.normalize(e, dim=1).cpu().numpy())
    return np.concatenate(out)
