"""P0 step 1: manifests, alignment and frozen-backbone embeddings for CACD, CACD-VS and FG-NET.

Outputs (never in git): /work/emb/<ds>.npz with orig/flip float16 embeddings and
/work/emb/<ds>.csv manifests. Small summaries go to $OUT.
"""
import json
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from aifr import align, backbone  # noqa: E402

D = "/work/data"; E = "/work/emb"; OUT = os.environ.get("OUT", "/tmp")
os.makedirs(E, exist_ok=True)
summary = {}


def manifests():
    keep = set(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "meta", "cacd_image.list")).read().split())
    rows = []
    for f in os.listdir(f"{D}/cacd/raw"):
        if f in keep:
            age, rest = f.split("_", 1)
            rows.append(dict(path=f"{D}/cacd/raw/{f}", file=f, age=int(age), name=rest.rsplit("_", 1)[0]))
    cacd = pd.DataFrame(rows).sort_values("file").reset_index(drop=True)
    summary["cacd_listed"] = len(keep); summary["cacd_found"] = len(cacd)
    vs = []
    for pid in range(4000):
        for side in (0, 1):
            vs.append(dict(path=f"{D}/cacdvs/CACD_VS/{pid:04d}_{side}.jpg", pair=pid, side=side,
                           fold=pid // 400, label=int(pid % 400 < 200)))
    vs = pd.DataFrame(vs)
    summary["cacdvs_missing"] = int((~vs.path.map(os.path.exists)).sum())
    fg = []
    for f in sorted(os.listdir(f"{D}/fgnet/FGNET/images")):
        stem = os.path.splitext(f)[0]
        subj = int(stem[:3]); age = int("".join(ch for ch in stem[4:] if ch.isdigit()))
        fg.append(dict(path=f"{D}/fgnet/FGNET/images/{f}", file=f, subject=subj, age=age,
                       pts=next((q for q in (f"{D}/fgnet/FGNET/points/{stem.lower()}.pts", f"{D}/fgnet/FGNET/points/{stem}.pts")
                                 if os.path.exists(q)), "")))
    fg = pd.DataFrame(fg)
    summary["fgnet_n"] = len(fg); summary["fgnet_subjects"] = int(fg.subject.nunique())
    summary["fgnet_pts_found"] = int(fg.pts.map(os.path.exists).sum())
    return cacd, vs, fg


_det = None


def _detector():
    global _det
    if _det is None:
        import torch
        from facexlib.detection import init_detection_model
        _det = init_detection_model("retinaface_resnet50", half=False, device="cuda")
        _det.eval()
        torch.set_grad_enabled(False)
    return _det


def _pick(dets, w, h):
    """dets: (n, 15) [x1,y1,x2,y2,score, 10 landmark coords]. Most central large face."""
    if dets is None or len(dets) == 0:
        return None
    c = np.array([w / 2, h / 2])
    def sc(d):
        area = (d[2] - d[0]) * (d[3] - d[1]); ctr = np.array([(d[0] + d[2]) / 2, (d[1] + d[3]) / 2])
        return area - 2.0 * float(((ctr - c) ** 2).sum())
    d = max(dets, key=sc)
    return np.asarray(d[5:15], dtype=np.float32).reshape(5, 2)


def align_paths(paths, tag, bs=64):
    """GPU RetinaFace (facexlib) per image; progress is pushed to the results branch."""
    from concurrent.futures import ThreadPoolExecutor
    t = time.time(); det = _detector()
    crops = np.zeros((len(paths), 112, 112, 3), np.uint8); ok = np.zeros(len(paths), np.int8)
    pool = ThreadPoolExecutor(8)
    for s0 in range(0, len(paths), bs):
        imgs = list(pool.map(cv2.imread, paths[s0:s0 + bs]))
        for k, img in enumerate(imgs):
            i = s0 + k
            if img is None:
                ok[i] = -1; continue
            h, w = img.shape[:2]
            scale = 1.0
            if max(h, w) > 640:
                scale = 640 / max(h, w); img_s = cv2.resize(img, (int(w * scale), int(h * scale)))
            else:
                img_s = img
            dets = det.detect_faces(img_s, 0.9)
            kp = _pick(dets, img_s.shape[1], img_s.shape[0])
            if kp is None:
                crops[i] = align.center_crop(img); ok[i] = 0
            else:
                crops[i] = align.norm_crop(img, kp / scale); ok[i] = 1
        if (s0 // bs) % 300 == 0:
            summary[f"{tag}_progress"] = f"{s0 + len(imgs)}/{len(paths)} in {time.time() - t:.0f}s"
            json.dump(summary, open(f"{OUT}/p0_summary.json", "w"), indent=1)
    summary[f"{tag}_align_sec"] = round(time.time() - t, 1)
    summary[f"{tag}_aligned_frac"] = float((ok == 1).mean())
    summary[f"{tag}_unreadable"] = int((ok == -1).sum())
    return crops, ok


def fg_align(fg):
    """Detector first (as for CACD); the annotated 68 points are a fallback when detection fails."""
    crops, ok = align_paths(fg.path.tolist(), "fgnet")
    for i in np.where(ok != 1)[0]:
        r = fg.iloc[i]
        try:
            img = cv2.imread(r.path)
            crops[i] = align.norm_crop(img, align.pts68_to_5(align.read_pts(r.pts))); ok[i] = 2
        except Exception:  # noqa: BLE001
            pass
    return crops, ok


def main():
    cacd, vs, fg = manifests()
    json.dump(summary, open(f"{OUT}/p0_summary.json", "w"), indent=1)
    model = backbone.load()
    summary["backbone_params"] = backbone.n_params(model)
    for tag, df in (("cacdvs", vs), ("fgnet", fg), ("cacd", cacd)):
        if tag == "fgnet":
            crops, ok = fg_align(df); summary["fgnet_pts_fallback"] = int((ok == 2).sum())
        else:
            crops, ok = align_paths(df.path.tolist(), tag)
        np.save(f"{E}/{tag}_crops.npy", crops)
        if tag != "cacd":
            cv2.imwrite(f"{OUT}/{tag}_grid.jpg", np.concatenate([np.concatenate(list(crops[i:i + 8]), 1) for i in range(0, 32, 8)], 0))
        t = time.time(); o, f = backbone.embed(model, crops)
        summary[f"{tag}_embed_sec"] = round(time.time() - t, 1)
        df = df.assign(aligned=ok)
        df.to_csv(f"{E}/{tag}.csv", index=False)
        np.savez(f"{E}/{tag}.npz", orig=o.astype(np.float16), flip=f.astype(np.float16))
        json.dump(summary, open(f"{OUT}/p0_summary.json", "w"), indent=1)
        print(tag, "done", flush=True)


if __name__ == "__main__":
    main()
