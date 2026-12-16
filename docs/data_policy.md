# Data policy (Tiered Data Release)

| Tier | Content | Status |
|---|---|---|
| 0 — internal MD corpus | full MD training set, raw trajectories, complete G(z) profiles, simulation configs, data-generation pipeline | private (not released) |
| 1 — Golden Benchmark | 64 audit compounds from the multi-replicate MD subset, replicas, run-to-run spread, convergence checks, QC, a few G(z) profiles; **role `label_audit` in v1.0** (used in model development; no independent-test metrics are reported on it) | public, `telplex/perm-bench`, CC BY-NC 4.0 for PERM materials |
| 2 — public evaluation data | `fold_s3` splits, `ChEMBL 37 Strict Novel` lists, `card_*_metrics.csv`, reproduction scripts | public, source licenses (`SOURCES.md`) |
| 3 — prediction database | predictions for 20–50 k drug-like compounds | not part of v1.0; decided after a distillation-risk and source-licence review |

v1.1 is planned to add a fully independent MD holdout (`role: independent_test`) never used for training, calibration or checkpoint selection, with an overlap check (InChIKey / protonation states / close analogues).

This repository contains no training data, no trajectories, no simulation pipeline and no training or distillation code.
