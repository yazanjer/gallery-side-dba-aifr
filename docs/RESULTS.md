# Results (traced: commit + config + seed)

Source branches: r/main_ir50 (commit ecaea7d), r/main_ir101 (commit 1f515ab); configs in each run folder (config.json); seeds 0-5; script src/analyze.py.

## Main grid, development sets (6 seeds; frozen deterministic)

### ir50

| measure | frozen | lora | last | full |
|---|---|---|---|---|
| B3FD TAR@1e-5 gap>=20 (primary) | 84.84 | 87.90 +/- 0.25 * | 87.07 +/- 0.29 * | 87.96 +/- 0.31 * |
| B3FD TAR@1e-5 child | 89.71 | 91.54 +/- 0.21 * | 90.17 +/- 0.61 | 91.49 +/- 0.31 * |
| B3FD rank-1 gap>=20 | 88.90 | 89.16 +/- 0.08 * | 89.26 +/- 0.19 | 89.09 +/- 0.13 |
| B3FD TAR@1e-4 | 97.42 | 97.57 +/- 0.03 * | 97.39 +/- 0.05 | 97.58 +/- 0.02 * |
| CACD TAR@1e-4 | 81.56 | 81.56 +/- 0.03 | 81.51 +/- 0.03 | 81.59 +/- 0.03 |
| AgeDB-30 acc | 94.37 | 94.43 +/- 0.15 | 94.43 +/- 0.17 | 94.45 +/- 0.18 |
| CALFW acc | 93.43 | 93.59 +/- 0.14 | 93.81 +/- 0.07 * | 93.57 +/- 0.08 |
| LFW acc (forgetting) | 99.42 | 99.42 +/- 0.02 | 99.31 +/- 0.06 | 99.41 +/- 0.02 |
| DBA: B3FD TAR@1e-5 gap>=20 | 92.04 | 94.31 +/- 0.22 * | 93.73 +/- 0.58 * | 94.14 +/- 0.10 * |
| DBA: AgeDB-30 acc | 96.22 | 96.32 +/- 0.10 | 96.58 +/- 0.12 * | 96.46 +/- 0.10 |
| trainable params (share) | 0.00 M (0.0 %) | 1.12 M (2.6 %) | 11.80 M (27.1 %) | 43.59 M (100.0 %) |
| train min / run (3 runs share an A40) | 0.0 | 14.6 | 4.9 | 12.3 |

### ir101

| measure | frozen | lora | last | full |
|---|---|---|---|---|
| B3FD TAR@1e-5 gap>=20 (primary) | 89.90 | 90.89 +/- 0.47 | 89.89 +/- 0.94 | 90.93 +/- 0.62 |
| B3FD TAR@1e-5 child | 92.62 | 93.30 +/- 0.52 | 90.87 +/- 1.13 | 92.16 +/- 0.85 |
| B3FD rank-1 gap>=20 | 96.97 | 96.93 +/- 0.25 | 96.43 +/- 0.29 | 96.78 +/- 0.21 |
| B3FD TAR@1e-4 | 98.17 | 98.13 +/- 0.04 | 97.99 +/- 0.05 * | 98.12 +/- 0.04 |
| CACD TAR@1e-4 | 84.26 | 84.17 +/- 0.04 | 84.05 +/- 0.02 * | 84.13 +/- 0.03 * |
| AgeDB-30 acc | 97.98 | 97.98 +/- 0.10 | 97.82 +/- 0.07 | 97.89 +/- 0.08 |
| CALFW acc | 95.97 | 96.02 +/- 0.08 | 95.98 +/- 0.08 | 96.01 +/- 0.05 |
| LFW acc (forgetting) | 99.80 | 99.78 +/- 0.03 | 99.80 +/- 0.03 | 99.78 +/- 0.03 |
| DBA: B3FD TAR@1e-5 gap>=20 | 98.52 | 98.48 +/- 0.15 | 98.29 +/- 0.36 | 98.26 +/- 0.30 |
| DBA: AgeDB-30 acc | 98.38 | 98.33 +/- 0.15 | 98.37 +/- 0.06 | 98.34 +/- 0.08 |
| trainable params (share) | 0.00 M (0.0 %) | 1.96 M (3.0 %) | 14.89 M (22.9 %) | 65.16 M (100.0 %) |
| train min / run (3 runs share an A40) | 0.0 | 23.5 | 7.7 | 19.3 |

`*` Holm-adjusted p < 0.05 vs frozen (one-sample t-test over 6 seeds; family = 3 methods x 10 measures x 2 backbones).
Full test list: results/dev_main_tests.csv.


## Single test evaluation (run once after the freeze; branch r/test commit d92a0fa; src/test_eval.py; B = 1000)

Mean +/- SD over 6 seeds; delta vs frozen (or vs frozen+DBA for +DBA arms) with identity-level paired bootstrap 95 % CI;
`*` = Holm-adjusted seed-level t-test p < 0.05 and bootstrap CI excluding 0. Frozen IR101 reproduces Study 1 exactly;
frozen IR50 differs by <= 0.2 points (re-aligned crops, bf16, float16 storage). LEACE rows: Study 1 final test (same backbones).

### ir50

| arm | FG-NET rank-1, gap>=20 | FG-NET rank-1 | CACD-VS all-pairs TAR@1e-3 | CACD-VS 10-fold acc |
|--- |
|--- |
|--- |
|--- |
|---|
| frozen | 48.02 | 93.31 | 95.75 | 99.40 |
| lora | 47.95 +/- 0.32 (-0.07 [-0.72, +0.57]) | 93.80 +/- 0.19 (+0.48 [+0.16, +0.88]) * | 95.74 +/- 0.01 (-0.02 [-0.06, +0.01]) | 99.33 +/- 0.07 (-0.07 [-0.14, -0.01]) |
| last | 48.12 +/- 0.21 (+0.10 [-0.79, +1.00]) | 93.78 +/- 0.19 (+0.47 [+0.10, +0.88]) * | 95.71 +/- 0.01 (-0.04 [-0.12, +0.00]) | 99.33 +/- 0.05 (-0.07 [-0.16, -0.00]) |
| full | 48.02 +/- 0.22 (-0.00 [-0.72, +0.70]) | 93.98 +/- 0.15 (+0.67 [+0.30, +1.11]) * | 95.72 +/- 0.02 (-0.03 [-0.09, +0.00]) | 99.37 +/- 0.07 (-0.03 [-0.09, +0.01]) |
| frozen+dba | 55.75 (+7.74 [+4.72, +10.95]) | 93.91 (+0.60 [-0.19, +1.39]) | 95.77 (+0.02 [-0.07, +0.05]) | 99.47 (+0.08 [-0.05, +0.20]) |
| lora+dba | 56.25 +/- 0.48 (+0.50 [-0.10, +1.10]) | 93.80 +/- 0.17 (-0.12 [-0.29, +0.05]) | 95.72 +/- 0.02 (-0.04 [-0.10, +0.00]) | 99.37 +/- 0.05 (-0.10 [-0.19, -0.02]) |
| last+dba | 56.55 +/- 0.50 (+0.79 [+0.04, +1.65]) | 93.81 +/- 0.28 (-0.10 [-0.53, +0.31]) | 95.69 +/- 0.02 (-0.08 [-0.16, +0.00]) | 99.40 +/- 0.07 (-0.08 [-0.17, -0.01]) |
| full+dba | 56.32 +/- 0.23 (+0.56 [+0.07, +1.15]) | 93.90 +/- 0.12 (-0.02 [-0.24, +0.17]) | 95.72 +/- 0.01 (-0.05 [-0.10, +0.01]) | 99.42 +/- 0.06 (-0.05 [-0.13, +0.01]) |
| leace (Study 1) | 47.95 | 93.56 | 95.67 | 99.27 |
| leace+dba_k5 (Study 1) | 55.92 | 93.83 | 95.70 | 99.34 |

### ir101

| arm | FG-NET rank-1, gap>=20 | FG-NET rank-1 | CACD-VS all-pairs TAR@1e-3 | CACD-VS 10-fold acc |
|--- |
|--- |
|--- |
|--- |
|---|
| frozen | 62.10 | 96.71 | 95.84 | 99.60 |
| lora | 61.97 +/- 0.64 (-0.13 [-1.16, +0.83]) | 96.37 +/- 0.19 (-0.33 [-0.59, -0.10]) | 95.84 +/- 0.00 (+0.00 [-0.00, +0.00]) | 99.57 +/- 0.02 (-0.03 [-0.06, +0.00]) |
| last | 62.73 +/- 0.63 (+0.63 [-1.09, +2.27]) | 96.26 +/- 0.22 (-0.45 [-0.93, -0.05]) | 95.83 +/- 0.01 (-0.01 [-0.03, +0.00]) | 99.60 +/- 0.00 (+0.00 [-0.00, +0.00]) |
| full | 62.00 +/- 0.80 (-0.10 [-1.06, +0.85]) | 96.34 +/- 0.10 (-0.37 [-0.78, -0.07]) * | 95.84 +/- 0.00 (+0.00 [-0.00, +0.00]) | 99.59 +/- 0.02 (-0.01 [-0.02, +0.00]) |
| frozen+dba | 69.25 (+7.14 [+4.91, +9.90]) | 96.61 (-0.10 [-0.41, +0.20]) | 95.85 (+0.01 [+0.00, +0.02]) | 99.60 (+0.00 [+0.00, +0.00]) |
| lora+dba | 69.35 +/- 0.53 (+0.10 [-0.88, +1.09]) | 96.27 +/- 0.08 (-0.33 [-0.71, -0.03]) * | 95.85 +/- 0.00 (-0.00 [-0.00, +0.00]) | 99.58 +/- 0.01 (-0.02 [-0.05, +0.00]) |
| last+dba | 71.63 +/- 1.05 (+2.38 [+0.00, +4.85]) | 96.17 +/- 0.22 (-0.43 [-0.80, -0.12]) | 95.83 +/- 0.01 (-0.02 [-0.05, +0.00]) | 99.60 +/- 0.00 (+0.00 [-0.00, +0.00]) |
| full+dba | 69.91 +/- 0.60 (+0.66 [-0.67, +2.10]) | 96.29 +/- 0.22 (-0.32 [-0.75, +0.02]) | 95.85 +/- 0.01 (+0.00 [-0.00, +0.01]) | 99.60 +/- 0.01 (-0.00 [-0.01, +0.00]) |
| leace (Study 1) | 61.67 | 96.87 | 95.84 | 99.60 |
| leace+dba_k5 (Study 1) | 69.25 | 96.61 | 95.85 | 99.59 |

Holm family: 2 backbones x 7 comparisons x 3 primary endpoints (Study 1 primaries); CACD-VS accuracy is a non-inferiority check.
frozen+DBA is deterministic, so it is tested by the bootstrap only: FG-NET rank-1 gap>=20 Holm-adjusted p < 0.001 on both
backbones (+7.74 IR50, +7.14 IR101); other endpoints not significant.

### Reading (test)
- Retraining does not improve the primary large-gap endpoint (FG-NET rank-1, gap >= 20) on either backbone: all deltas within
  +/- 0.7 points with CIs spanning 0 (IR50 and IR101), although the same methods raised the B3FD-dev large-gap TAR by about 3 points
  on IR50. The dev gain does not transfer from the training domain (B3FD) to FG-NET or CACD-VS.
- FG-NET overall rank-1: small gain on IR50 (+0.5 to +0.7, significant) and a small loss on IR101 (-0.3 to -0.45).
- CACD-VS: unchanged within 0.1 point (non-inferior).
- DBA on the frozen model: +7.1 to +7.7 points on the primary endpoint, larger than any retraining effect; retraining on top
  of DBA adds at most +0.8 (IR50) / +2.4 (IR101, last-stage, CI touching 0), not significant after Holm.

## LAG single evaluation (19 Dec 2026, branch r/lag, code 0f5d489)
Clean set (2,831 images / 745 ids, overlap with B3FD-train and AgeDB removed), primary rank-1 young->adult; source r/lag:clean/lag_eval.json and clean/lag_tests.csv. Arms average available adapter seeds (IR50 last 5, IR101 full 4, others 6). Table: manuscript/table_lag.tex.
- IR50: frozen 53.37, frozen+DBA 52.80 (-0.57, Holm 1.0); LoRA 53.52, last 54.28 (+0.91, Holm 0.12), full 53.52. TAR@1e-3 47.30 -> 51.51 with DBA.
- IR101: frozen 78.50, frozen+DBA 79.77 (+1.28, p_boot 0.044, Holm 0.31); LoRA 77.17, last 77.47, full 76.54 (-1.95, Holm 0.085). TAR@1e-3 71.57 -> 76.71.
- Full set (r/lag:lag_eval.json): same pattern.
Rounds 2, 2b and 3 (development only): pilot log; all gates failed.
