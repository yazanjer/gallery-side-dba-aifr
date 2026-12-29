"""LAG (Large Age-Gap; Bianco, Pattern Recognit. Lett. 90, 2017): untouched test set of round 2.

3,828 images of 1,010 celebrities; <id>/ holds adult/old images, <id>/y/ child/young images. The images are tight
200x200 face crops, so each is padded (replicated border, 50 % per side) before GPU RetinaFace five-point alignment
(Study 1 pipeline, pilot/p0_embed.align_paths); a face that is not detected falls back to a centre crop.
Outputs /work/crops/lag.npy (n,112,112,3) BGR, lag_idx.npy, /work/emb/lag.csv (path, name, young). The images are
never committed or released (licence: academic use, no redistribution). Nothing is scored here.
"""
import json, os, sys, time, zipfile
import cv2, numpy as np, pandas as pd

sys.path.insert(0, os.environ.get("HARNESS", "harness") + "/pilot"); sys.path.insert(0, os.path.dirname(__file__))
import common as K  # noqa: E402

Z = sys.argv[1] if len(sys.argv) > 1 else f"{K.W}/lag/LAG200.zip"
R = f"{K.W}/lag/raw"; Pd = f"{K.W}/lag/pad"; OUT = os.environ.get("OUT", "/tmp")
t = time.time()
if not os.path.isdir(R):
    zipfile.ZipFile(Z).extractall(R)
rows = []
for name in sorted(os.listdir(R)):
    d = f"{R}/{name}"
    if not os.path.isdir(d):
        continue
    for sub, young in (("", 0), ("y", 1)):
        dd = os.path.join(d, sub)
        if os.path.isdir(dd):
            rows += [dict(path=os.path.join(dd, f), name=name, young=young) for f in sorted(os.listdir(dd)) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
df = pd.DataFrame(rows); os.makedirs(Pd, exist_ok=True); pp = []
for i, p in enumerate(df.path):
    im = cv2.imread(p); q = f"{Pd}/{i:05d}.png"
    if im is not None:
        h, w = im.shape[:2]; im = cv2.copyMakeBorder(im, h // 2, h // 2, w // 2, w // 2, cv2.BORDER_REPLICATE); cv2.imwrite(q, im)
    pp.append(q)
import p0_embed as P  # noqa: E402
cr, ok = P.align_paths(pp, "lag")
os.makedirs(K.C, exist_ok=True); os.makedirs(K.E, exist_ok=True)
np.save(f"{K.C}/lag.npy", cr); np.save(f"{K.C}/lag_idx.npy", np.arange(len(df)))
df["aligned"] = ok; df.to_csv(f"{K.E}/lag.csv", index=False)
s = dict(images=len(df), identities=int(df.name.nunique()), young=int(df.young.sum()), adult=int((df.young == 0).sum()),
         ids_with_both=int((df.groupby("name").young.nunique() == 2).sum()), aligned_frac=float((ok == 1).mean()),
         unreadable=int((ok == -1).sum()), sec=round(time.time() - t))
json.dump(s, open(f"{OUT}/lag_prep.json", "w"), indent=1); print("LAG_PREP", json.dumps(s))
