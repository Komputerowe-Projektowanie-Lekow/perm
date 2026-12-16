# External checks of `perm-1-mono` (results, including unfavourable ones)

These checks were run on the released network `perm-1-mono` on 2026-12-03. They are exploratory and were not part of the reference-route validation cards. **They show where PERM does *not* beat simple baselines.** Read them before relying on a prediction.

## PAMPA and Caco-2 (TDC `PAMPA_NCATS`, `Caco2_Wang`)

PAMPA, 1 694 molecules in the model's domain; metric AUROC (95 % CI, bootstrap over scaffold clusters):

| method | AUROC |
|---|---|
| `perm-1-mono` inner-membrane output (`log10P_im_neutral` for `ion_kind = none`, `log10P_im_cation` for bases) | 0.586 [0.534; 0.639] |
| −TPSA, no fitting | 0.661 [0.609; 0.711] |
| logistic regression on [Crippen logP, MW, TPSA] fitted on PAMPA (cross-validated) | 0.649 [0.594; 0.699] |
| random forest on descriptors + ECFP4 trained on the same MD labels as PERM | 0.625 [0.578; 0.673] |
| Crippen logP, no fitting | 0.474 [0.417; 0.535] |

Caco-2 (Spearman, n = 542 in range): `perm-1-mono` 0.165, −TPSA 0.563, RF trained on MD labels 0.245.

How to read this:

* PERM predicts a simulated *E. coli* inner-membrane quantity; PAMPA is an artificial lipid membrane under other conditions. Lack of advantage does not prove the model wrong, but it **is not external confirmation** either, and the concern that the labels are simulations, not measurements, **remains open**.
* PAMPA is not external to the training corpus: 1 682 of the 1 694 molecules (99 %) are in the reference set (a PAMPA addition to the pretraining data); only 8 have a maximum Tanimoto similarity below 0.4, so no "strict novel" stratum exists for PAMPA.
* `ret_wt` / `−q` fall below 0.5 on PAMPA (0.408 / 0.410) and should not be used as permeability proxies.

## Gram-negative MIC panels (ChEMBL-derived), `ret_wt`

Concordance C of `ret_wt` is 0.54–0.61 across four panels; in the "strict novel" subset (Tanimoto < 0.4 to the reference set) 0.591 for *E. coli* and 0.606 for *P. aeruginosa*, not worse than on the full panels. It is **not better than simple baselines** (a 7-feature eNTRy-like score is at least as good as `ret_wt` on the full panels; a random forest is about equal). The inner-membrane outputs give C ≈ 0.50 on MIC. Panels are not independent of the pretraining corpus (it contains ChEMBL and CO-ADD *E. coli* MIC data), and MIC also depends on target potency, which PERM does not model, so C ≈ 0.5–0.6 is expected.

## Reference-route comparison (not `perm-1-mono`)

A gradient-boosted model on descriptors + ECFP4 + a 64-component PCA of the PERM embedding is better than the hybrid reference route on `ret_tolc` (BSS 0.464 vs 0.443; difference +0.022 [+0.013; +0.030]).

## Gate coverage

`perm-1-gate` accepts 78.0 % [77.9; 78.1] of 829 400 ChEMBL-derived library compounds (63 % of Gram-negative MIC compounds, 70 % of compounds with `max_phase ≥ 1`); see `applicability_domain.md`.

## Not done

Gradient attributions for `perm-1-mono`, functional-group counterfactuals, five-seed variance of the inner-membrane model, and a label-based out-of-fold evaluation of the distilled student.
