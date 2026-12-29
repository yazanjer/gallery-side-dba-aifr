"""Dev-set results of the main grid (6 seeds) -> docs/RESULTS.md section and results/dev_main.csv.
Frozen is deterministic (one run), so each retrained method is tested with a one-sample t-test of its seed values
against the frozen value; Holm correction over all methods x measures x backbones; effect size d = mean diff / SD.
usage: python src/analyze.py <dir with main_ir50/main and main_ir101/main>"""
import csv, glob, json, re, statistics as st, sys
from collections import defaultdict
from scipy import stats

ROOT = sys.argv[1]
M = [("b3fd_dev_tar1e-5[gap>=20]", "B3FD TAR@1e-5 gap>=20 (primary)"), ("b3fd_dev_tar1e-5[child]", "B3FD TAR@1e-5 child"),
     ("b3fd_dev_rank1_gap>=20", "B3FD rank-1 gap>=20"), ("b3fd_dev_tar1e-4", "B3FD TAR@1e-4"),
     ("cacd_dev_tar1e-4", "CACD TAR@1e-4"), ("agedb_30_acc", "AgeDB-30 acc"), ("calfw_acc", "CALFW acc"),
     ("lfw_acc", "LFW acc (forgetting)"), ("dba_b3fd_dev_tar1e-5[gap>=20]", "DBA: B3FD TAR@1e-5 gap>=20"),
     ("dba_agedb_30_acc", "DBA: AgeDB-30 acc")]
METH = ["frozen", "lora", "last", "full"]
rows, tests = [], []
for bb in ("ir50", "ir101"):
    D, T, I = defaultdict(dict), defaultdict(list), {}
    for f in glob.glob(f"{ROOT}/main_{bb}/main/*/dev.json"):
        m = re.match(rf"{bb}_(\w+?)_s(\d)$", f.split("/")[-2]); meth, s = m.group(1), int(m.group(2))
        D[meth][s] = json.load(open(f)); inf = json.load(open(f.replace("dev.json", "info.json")))
        T[meth].append(inf["train_sec"]); I[meth] = inf
    for meth in METH:
        v = D[meth]; r = dict(backbone=bb, method=meth, n=len(v), trainable=I[meth]["trainable"],
                             share=I[meth]["share"], train_min=st.mean(T[meth]) / 60)
        for k, _ in M:
            x = [v[s][k] for s in sorted(v)]; r[k] = st.mean(x); r[k + "_sd"] = st.stdev(x) if len(x) > 1 else 0.0
            if meth != "frozen":
                diff = [a - D["frozen"][0][k] for a in x]; sd = st.stdev(diff)
                p = stats.ttest_1samp(diff, 0).pvalue if sd > 0 else 1.0
                tests.append(dict(backbone=bb, method=meth, measure=k, diff=st.mean(diff), d=st.mean(diff) / sd if sd else 0, p=p))
        rows.append(r)
tests.sort(key=lambda t: t["p"]); run = 0
for i, t in enumerate(tests):
    run = max(run, min(1.0, (len(tests) - i) * t["p"])); t["p_holm"] = run
import os; os.makedirs("results", exist_ok=True)
with open("results/dev_main.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open("results/dev_main_tests.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(tests[0])); w.writeheader(); w.writerows(tests)
out = ["## Main grid, development sets (6 seeds; frozen deterministic)", ""]
for bb in ("ir50", "ir101"):
    R = {r["method"]: r for r in rows if r["backbone"] == bb}
    out += [f"### {bb}", "", "| measure | " + " | ".join(METH) + " |", "|---" * (len(METH) + 1) + "|"]
    for k, lab in M:
        cells = []
        for meth in METH:
            r = R[meth]; c = f"{r[k]:.2f}" + (f" +/- {r[k+'_sd']:.2f}" if meth != "frozen" else "")
            t = next((t for t in tests if t["backbone"] == bb and t["method"] == meth and t["measure"] == k), None)
            if t and t["p_holm"] < 0.05: c += " *"
            cells.append(c)
        out.append(f"| {lab} | " + " | ".join(cells) + " |")
    out.append("| trainable params (share) | " + " | ".join(f"{R[m]['trainable']/1e6:.2f} M ({100*R[m]['share']:.1f} %)" for m in METH) + " |")
    out.append("| train min / run (3 runs share an A40) | " + " | ".join(f"{R[m]['train_min']:.1f}" for m in METH) + " |")
    out.append("")
out += ["`*` Holm-adjusted p < 0.05 vs frozen (one-sample t-test over 6 seeds; family = 3 methods x 10 measures x 2 backbones).",
        "Full test list: results/dev_main_tests.csv.", ""]
print("\n".join(out))
