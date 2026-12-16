# Distillation parity: reference `Perm-1` vs `perm-1-mono`

`Perm-1` is the validated reference route (5 × Foundation-L for inner-membrane permeability, hybrid LR+HGB+RF heads for retention, 5-fold CV, GPU/bf16). `perm-1-mono` is a single 115.4 M-parameter network distilled from it on CPU (fp32) and is the checkpoint released in v1.0. All validation cards (inner membrane, retention, calibration, screening, OOD) were computed for the **reference** route. They are **not** results of `perm-1-mono`.

## What was measured

**A. Agreement of `perm-1-mono` with the frozen reference route on molecules the student never saw.**
171 fold-0 test molecules that are not in the 61 507-molecule distillation pool (the reference route did see them); 154 are in scope.
Gate decisions (`status`, `ion_kind`): **171/171 identical**; all 16 contract columns present and identical in structure.

| output | n | Pearson r | MAE | p95 abs. error | max abs. error | bias (mono − reference) |
|---|---|---|---|---|---|---|
| `log10P_im_neutral` | 154 | 0.984 | 0.121 | 0.298 | 0.980 | +0.010 |
| `log10P_im_cation` | 154 | 0.989 | 0.132 | 0.321 | 0.679 | −0.003 |
| `q` | 154 | 0.875 | 0.083 | 0.202 | 0.294 | −0.007 |
| `ret_tolc` | 154 | 0.918 | 0.103 | 0.306 | 0.467 | +0.015 |
| `ret_wt` | 154 | 0.870 | 0.077 | 0.266 | 0.468 | −0.002 |
| `retention_proxy` (= 1 − q) | 154 | 0.875 | 0.083 | 0.202 | 0.294 | +0.007 |
| `pi90_*` | – | constants 1.53 / 1.77, identical by construction | | | | |

Inner-membrane permeability follows the reference at the level of the spread of the reference ensemble itself (5 teacher models differ by 0.116 / 0.138 MAE). **Retention outputs scatter clearly more on new scaffolds (r ≈ 0.87–0.92) than on the distillation pool (r ≈ 0.95–0.99)**; generalisation of the retention outputs to new scaffolds is not confirmed at the 0.97 fidelity target.

**B. Fidelity on a hold-out of the distillation pool** (400 molecules, seen by the reference route): inner membrane r = 0.9976, retention r = 0.9831 against the teacher. MAE vs teacher: IM 0.083 / 0.098 (neutral / cation), q 0.041, `ret_tolc` 0.031, `ret_wt` 0.041.

**C. Independent proof of the distillation idea (GPU pilot, fold 0 held out of both MD and S3 data):** change vs the reference of IM +0.0035, q +0.0029, `ret_tolc` +0.0004, `ret_wt` +0.0009; confidence intervals include 0.

## What is *not* available (stated explicitly)

* **No label-based out-of-fold comparison.** The released student and its teacher are production models trained on 100 % of the data, so Brier/RMSE of `perm-1-mono` on any fold of the reference CV is in-sample and **must not be compared with the reference OOF numbers**. A 5-fold CV of the student has not been run.
* **`pi90` was not re-estimated** for `perm-1-mono`; the reference constants are reused. Empirical coverage (86–94 % across scaffold folds) is a property of the reference route.
* Differences in chemistry-series fidelity (e.g. `q` on narrow chemical series) are not quantified in this release.
* Differences from the reference implementation: fp32 CPU numerics (reference: bf16 GPU), reasoning effort fixed to 1/4, initial weights `xxl_C1_f-1_s0`, no head warm-up stage.

## Software parity (public code vs research code)

At release the inference stack was checked against the research implementation on 36 molecules (`examples/parity_input.csv`; outputs of the research implementation in `examples/parity_reference_output.csv`): all float outputs within 1·10⁻⁴, for in-scope, out-of-scope and invalid inputs, with 1 and N threads (raw values of acids and zwitterions with `--keep-out-of-scope` as well), and gate decisions identical for 35 of the 36 molecules. The exception is paracetamol hydrochloride: the phenol correction of the gate (see `applicability_domain.md`) turns the reference `out_of_scope_acid` into `ok`; its values still equal the reference raw values. That and the stricter input checks of `model_contract.md` (non-ASCII characters and spaces, radicals, unsupported elements) are the deliberate differences between the public code and the research implementation. Exact RDKit and library versions are pinned in `environment.yml` because conformer-ensemble features change between RDKit patch releases.
