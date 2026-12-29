"""Round 2b (child-rich training): locate and download the full AgeDB (Moschoglou et al., CVPRW 2017; 16,488 images,
568 identities, ages 1-101) from a public mirror. Original file names are <imgid>_<Name>_<age>_<gender>.jpg.

Tries Kaggle datasets returned by a search for "agedb" (smallest first, <= 4 GB), then a Hugging Face mirror; stops at
the first copy with >= 15,000 parseable file names. Writes $OUT/agedb_source.json and prints AGEDB_ROOT <dir>.
The images are never committed or released (AgeDB licence: non-commercial research).
"""
import csv, io, json, os, re, subprocess, sys

OUT = os.environ.get("OUT", "/tmp"); W = os.environ.get("AIFR_WORK", "/work") + "/data/agedb"
PAT = re.compile(r"^(\d+)_(.+?)_(\d{1,3})_([mfMF])\.(jpg|jpeg|png)$")
log = {"tried": []}


def count(root):
    n = 0
    for _, _, fs in os.walk(root):
        n += sum(bool(PAT.match(f)) for f in fs)
    return n


def done(root, src):
    log.update(source=src, root=root, n_parsed=count(root))
    json.dump(log, open(f"{OUT}/agedb_source.json", "w"), indent=1); print("AGEDB_ROOT", root, flush=True); sys.exit(0)


def size_b(s):
    m = re.match(r"^\s*([\d.]+)\s*([KMGT]?B?)\s*$", str(s), re.I)
    if not m:
        return None
    return float(m.group(1)) * {"": 1, "B": 1, "K": 1e3, "KB": 1e3, "M": 1e6, "MB": 1e6, "G": 1e9, "GB": 1e9, "T": 1e12, "TB": 1e12}[m.group(2).upper()]


refs = []
for q in ("agedb", "age db face", "agedb 16488"):
    r = subprocess.run(["kaggle", "datasets", "list", "-s", q, "--csv", "--max-size", "4000000000"], capture_output=True, text=True)
    if r.returncode != 0:
        r = subprocess.run(["kaggle", "datasets", "list", "-s", q, "--csv"], capture_output=True, text=True)
    for row in csv.DictReader(io.StringIO(r.stdout)):
        if row.get("ref") and row["ref"] not in [x[0] for x in refs]:
            refs.append((row["ref"], size_b(row.get("size", "")) or row.get("totalBytes") or 0, row.get("title", "")))
log["kaggle_candidates"] = refs
refs.sort(key=lambda x: ("30" in x[0].split("/")[-1], "agedb" not in x[0].lower()))  # full AgeDB before AgeDB-30 pair sets
for ref, sz, title in refs:
    try:
        if float(sz or 0) > 4e9:
            continue
    except ValueError:
        pass
    d = f"{W}/{ref.replace('/', '__')}"; os.makedirs(d, exist_ok=True)
    r = subprocess.run(["timeout", "1200", "kaggle", "datasets", "download", "-d", ref, "-p", d, "--unzip", "-q"], capture_output=True, text=True)
    n = count(d); log["tried"].append(dict(ref=ref, rc=r.returncode, n_parsed=n, err=r.stderr[-300:]))
    json.dump(log, open(f"{OUT}/agedb_source.json", "w"), indent=1)
    if n >= 15000:
        done(d, f"kaggle:{ref}")
    sample = []
    for root, _, fs in os.walk(d):
        sample += [os.path.join(root, f)[len(d):] for f in fs[:3]]
        if len(sample) > 12:
            break
    log["tried"][-1]["sample"] = sample
    subprocess.run(["rm", "-rf", d])

# Hugging Face mirror (images stored as files or in parquet shards)
try:
    from huggingface_hub import snapshot_download
    for repo in ("Mohammadjamalmaamo/agedb",):
        d = f"{W}/hf__{repo.replace('/', '__')}"
        snapshot_download(repo, repo_type="dataset", local_dir=d, token=os.environ.get("HF_TOKEN") or None, max_workers=16)
        n = count(d); ent = dict(ref=f"hf:{repo}", n_parsed=n)
        if n < 15000:  # parquet with image bytes: write files using any name-like column
            import pandas as pd
            shards = [os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs if f.endswith(".parquet")]
            ent["parquet"] = len(shards); k = 0
            for s in shards:
                t = pd.read_parquet(s); ent.setdefault("columns", list(t.columns))
                for _, row in t.iterrows():
                    img = next((row[c] for c in t.columns if isinstance(row[c], dict) and "bytes" in row[c]), None)
                    if img is None:
                        continue
                    nm = os.path.basename(str(img.get("path") or ""))
                    if not PAT.match(nm):
                        continue
                    os.makedirs(f"{d}/img", exist_ok=True); open(f"{d}/img/{nm}", "wb").write(img["bytes"]); k += 1
            ent["written"] = k; n = count(d)
        log["tried"].append(ent)
        if n >= 15000:
            done(d, f"hf:{repo}")
except Exception as e:  # noqa: BLE001
    log["tried"].append(dict(ref="hf", err=repr(e)[-300:]))
json.dump(log, open(f"{OUT}/agedb_source.json", "w"), indent=1); print("AGEDB_NOT_FOUND", flush=True); sys.exit(2)
