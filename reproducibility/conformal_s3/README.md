# 90 % decisions for the S3 outputs (`q_set90`, `ret_tolc_set90`, `ret_wt_set90`, contract v1.1)

Scripts and numeric results behind the three decision columns of contract v1.1. The weights are unchanged; the cut points live in the weights repository (`configs/calibration.json`, block `s3_sets90`).

## What the decision is
The S3 labels are binary (0/1), so `q`, `ret_tolc` and `ret_wt` are probabilities of an event and no numeric interval is defined for them. Each output gets a **class-conditional (Mondrian) split-conformal decision** at the 90 % level: `negative` if the output is below `low`, `positive` if above `high`, `uncertain` otherwise (the cut points themselves are `uncertain`; an empty output gives an empty decision). `uncertain` means that neither class can be excluded at the 90 % level; it is not a mean, an interval or a probability. The coverage is at least 90 % separately for each true class, on average over molecules; it is not a per-molecule or per-chemotype guarantee.

| output | `low` | `high` | `positive` means | `uncertain` share, out-of-fold pool |
|---|---|---|---|---|
| `q` | 0.3405 | 0.6606 | `q = 1`, efflux-sensitive | 52.9 % |
| `ret_tolc` | 0.2982 | 0.6539 | label 1, retained in the ΔtolC strain | 22.8 % |
| `ret_wt` | 0.1291 | 0.4293 | label 1, retained in the wild type | 32.7 % |

Cut points: 5-fold out-of-fold pool of the reference route (n = 2 570 / 5 405 / 5 404), Platt scaling for `ret_tolc` and `ret_wt` as in production, class threshold = the ⌈(n_c + 1)(1 − 0.1)⌉-th smallest nonconformity score of class c (`s(x,1) = 1 − p`, `s(x,0) = p`). `t0 + t1 ≥ 1` guarantees that the sets are never empty.

## Evidence (see `results/`)
* **Why class-conditional.** Marginal conformal prediction fails for the unbalanced `ret_wt` (24 % positives): coverage 0.975 for class 0 but **0.655** for class 1. Mondrian gives 0.900–0.902 per class for all three outputs (nested validation by folds, `results/audit_teacher_oof.log`).
* **Transfer to a distilled student.** No labelled molecules unseen by the released student exist, so a **pilot student** (same recipe, fold 0 removed from the teacher and from the student's pool) was run on the 1 046 S3 test molecules of fold 0 (496 with a `q` label); cut points from folds 1–4 only (`results/audit_pilot_student.log`). Coverage per class (`Y=0` / `Y=1`): `q` 0.915 / 0.916, `ret_tolc` 0.884 / 0.915, `ret_wt` 0.914 / 0.935; `uncertain` share 58 % / 25 % / 37 %. The cells have about 240–780 molecules (95 % margin about ±0.02–0.04). One pilot and one fold, not the released weights: the transfer holds by analogy of the recipe, not by identity.
* **Why no numeric bands.** Isotonic calibration bands (bootstrap by scaffold) were rejected: the score of a molecule lies outside its own band for 20 % (`q`), 8 % (`ret_tolc`) and 41 % (`ret_wt`) of the molecules, and on the pilot student they covered the observed rate in only 3/8, 6/8 and 6/8 score bins.

## Files
| file | role |
|---|---|
| `calibrate_sets.py` | cut points from the out-of-fold pool → `results/s3_sets90.json` |
| `audit_teacher_oof.py` | nested audit on the out-of-fold pool: marginal vs Mondrian sets, bands |
| `audit_pilot_student.py` | coverage of sets and bands on the pilot student's predictions |
| `test_s3_sets_rule.py` | tests of the decision rule in `src/calibration.py` (boundaries, NaN, definition, config); runs without research data |
| `results/` | logs of the three scripts and `s3_sets90.json` |

## Inputs and reproducibility
The scripts read research data that is **not redistributed**: the out-of-fold predictions of the reference route, the S3 labels with their fold assignment, and the pilot student's predictions (an internal research checkpoint). They are published to document exactly how the numbers were obtained. With access to the research tree: `PERM_RESEARCH_ROOT=<tree> python calibrate_sets.py`, `... audit_teacher_oof.py`, `... audit_pilot_student.py <pilot_predictions.csv>`. `python reproducibility/conformal_s3/test_s3_sets_rule.py` needs only this repository (set `PERM_WEIGHTS_DIR` to also check a local copy of the weights repository against `results/s3_sets90.json`).
