"""Paths, splits and stored-crop access shared by the Study 3 scripts.

The Study 1 harness is in harness/ (HARNESS points to it); its manifests (/work/emb/*.csv) and cached frozen embeddings define every split, so Study 3 trains and evaluates
on exactly the identities of Study 1.

Training data: B3FD-train only (identities excluded against every evaluation corpus in Study 1; 10 % identity-disjoint
B3FD-dev held out with the Study 1 split). CACD is not used for training, because CACD-VS identities are CACD
identities (Study 1 matched 1,969 of them); CACD-dev serves for development only.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.environ.get("HARNESS", "harness") + "/src")
from aifr import data  # noqa: E402

WK = os.environ.get("AIFR_WORK", "/work")
E = f"{WK}/emb"; C = f"{WK}/crops"; W = f"{WK}/data"
BB = {"ir50": ("adaface_ir50_casia", "minchul/cvlface_adaface_ir50_casia"),
      "ir101": ("arcface_ir101", "minchul/cvlface_arcface_ir101_webface4m"),
      "ir18": ("adaface_ir18_casia", "minchul/cvlface_adaface_ir18_casia")}
LFWFAM = ("agedb_30", "calfw", "lfw")


def suffix(bb_key: str) -> str:
    name = BB[bb_key][0]
    return "" if name == "arcface_ir101" else f"__{name}"


def b3fd_masks(df: pd.DataFrame):
    keep = df.excluded.values == 0
    tr, dv = data.cacd_split(df, exclude_names=set(df.name[~keep]))
    multi = df.name.map(df.name.value_counts()).values >= 2
    return tr & multi, dv & multi


def cacd_dev_mask(df: pd.DataFrame):
    return data.cacd_split(df)[1]


def rows_needed():
    """Manifest rows whose crops are stored: {ds: (df, row index array)}."""
    out = {}
    b = pd.read_csv(f"{E}/b3fd.csv"); tr, dv = b3fd_masks(b); out["b3fd"] = (b, np.where(tr | dv)[0])
    c = pd.read_csv(f"{E}/cacd.csv"); out["cacd"] = (c, np.where(cacd_dev_mask(c))[0])
    for ds in ("cacdvs", "fgnet"):
        d = pd.read_csv(f"{E}/{ds}.csv"); out[ds] = (d, np.arange(len(d)))
    return out


def crops(ds: str, mmap: bool = True):
    """(crops uint8 BGR (n,112,112,3), manifest row index (n,))."""
    x = np.load(f"{C}/{ds}.npy", mmap_mode="r" if mmap else None)
    return x, np.load(f"{C}/{ds}_idx.npy")


def lfwfam(name: str):
    z = np.load(f"{C}/lfwfam_{name}.npz"); return z["x"], z["lab"]


def cached(ds: str, bb_key: str):
    """Cached frozen (orig, flip) float32 embeddings of the full manifest (Study 1)."""
    z = np.load(f"{E}/{ds}{suffix(bb_key)}.npz")
    return z["orig"].astype(np.float32), z["flip"].astype(np.float32)


def nrm(x):
    n = np.linalg.norm(x, axis=1, keepdims=True); n[n == 0] = 1
    return (x / n).astype(np.float32)
