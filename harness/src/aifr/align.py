"""Face alignment to the standard 112x112 ArcFace template.

CACD / CACD-VS: five landmarks from the insightface RetinaFace detector (det_10g, buffalo_l pack).
FG-NET: five landmarks derived from the 68 manually annotated points shipped with the corpus.
Images where no face is detected are centre-cropped and flagged (`aligned=0`), never dropped,
so that every evaluation pair remains defined.
"""
from __future__ import annotations

import numpy as np
import cv2

ARC_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                    [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def norm_crop(img: np.ndarray, kps: np.ndarray, size: int = 112) -> np.ndarray:
    M, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), ARC_DST, method=cv2.LMEDS)
    return cv2.warpAffine(img, M, (size, size), borderValue=0.0)


def center_crop(img: np.ndarray, size: int = 112, frac: float = 0.75) -> np.ndarray:
    h, w = img.shape[:2]
    s = int(min(h, w) * frac)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return cv2.resize(img[y0:y0 + s, x0:x0 + s], (size, size))


def pts68_to_5(p: np.ndarray) -> np.ndarray:
    """68-point (iBUG ordering, as in FG-NET .pts) to the 5 ArcFace landmarks."""
    le = p[36:42].mean(0); re = p[42:48].mean(0)
    return np.stack([le, re, p[30], p[48], p[54]]).astype(np.float32)


def read_pts(path: str) -> np.ndarray:
    lines = open(path).read().split("{")[1].split("}")[0].strip().splitlines()
    return np.array([[float(v) for v in l.split()] for l in lines if l.strip()], dtype=np.float32)


class Detector:
    def __init__(self, det_size: int = 320, ctx: int = 0):
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"],
                                providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.app.prepare(ctx_id=ctx, det_size=(det_size, det_size))

    def align(self, img_bgr: np.ndarray) -> tuple[np.ndarray, int]:
        faces = self.app.get(img_bgr)
        if not faces:
            return center_crop(img_bgr), 0
        h, w = img_bgr.shape[:2]
        c = np.array([w / 2, h / 2])
        # prefer the most central among large faces
        def score(f):
            b = f.bbox; area = (b[2] - b[0]) * (b[3] - b[1])
            d = np.linalg.norm((b[:2] + b[2:]) / 2 - c)
            return area - 2.0 * d * d
        f = max(faces, key=score)
        return norm_crop(img_bgr, f.kps), 1
