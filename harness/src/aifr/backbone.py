"""Frozen recognition backbone: ArcFace IR101 trained on WebFace4M (CVLface release, ~65 M parameters).

The model is evaluated in inference mode only; no gradient ever reaches it. Embeddings of the
original and horizontally flipped crop are both stored; the evaluation embedding is their sum.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

REPO = "minchul/cvlface_arcface_ir101_webface4m"


def load(device: str = "cuda", repo: str = REPO):
    from huggingface_hub import snapshot_download
    from transformers import AutoModel
    path = snapshot_download(repo, local_dir=os.path.expanduser(f"~/.cvlface/{repo.split('/')[-1]}"),
                             token=os.environ.get("HF_TOKEN") or None)
    for k in [k for k, m in sys.modules.items() if ".cvlface" in (getattr(m, "__file__", "") or "")]:
        del sys.modules[k]  # each release ships its own 'models' package; never reuse another release's modules
    cwd = os.getcwd(); os.chdir(path); sys.path.insert(0, path)
    try:
        model = AutoModel.from_pretrained(path, trust_remote_code=True)
    finally:
        os.chdir(cwd); sys.path.pop(0)
    for m in model.modules():  # AdaFace releases flatten with .view(), which fails on non-contiguous activations
        if type(m).__name__ == "Flatten":
            m.forward = lambda input: input.reshape(input.size(0), -1)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.inference_mode()
def embed(model, crops_bgr: np.ndarray, device: str = "cuda", bs: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """crops_bgr: (N,112,112,3) uint8 BGR. Returns (orig, flip) float32 embeddings (N,512)."""
    outs, flips = [], []
    for i in range(0, len(crops_bgr), bs):
        x = torch.from_numpy(crops_bgr[i:i + bs][..., ::-1].copy()).to(device)  # BGR->RGB
        x = x.permute(0, 3, 1, 2).float().div(255).sub(0.5).div(0.5).contiguous()
        for t, store in ((x, outs), (torch.flip(x, dims=[3]), flips)):
            y = model(t)
            if isinstance(y, (tuple, list)):
                y = y[0]
            store.append(y.float().cpu().numpy())
    return np.concatenate(outs), np.concatenate(flips)
