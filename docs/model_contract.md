# PERM v1 model contract (`perm-1.0-mono`)

This is the exact behaviour of `python predict.py` / `src.inference.PermPredictor` in version 1.1.0 (contract v1.1; the first 16 output columns are those of v1.0). Anything not listed here is not part of v1.

## Input

CSV with a `smiles` column (optional `id`), or `--smiles`. Input is canonicalised with RDKit (whole SMILES, so the result does not depend on the spelling: random SMILES enumerations of 7 molecules differ by ≤ 3·10⁻⁷ in every output). The gate, the atom graph and the atom encodings (MoLFormer, CheMeleon atom states) see the **largest fragment** (by SMILES string length); the RDKit descriptors, the Morgan fingerprint and the CheMeleon and Uni-Mol molecule embeddings are computed on the whole canonical SMILES, as in the reference implementation (checked on paracetamol and its hydrochloride: these four blocks differ, the graph and the atom encodings are identical).

* **Salts and mixtures.** Every other fragment must be the main molecule again (2:1 salts) or a known counter-ion or solvent, compared after neutralisation (chloride = HCl, acetate = acetic acid): halides, Li⁺, Na⁺, K⁺, Mg²⁺, Ca²⁺, NH₄⁺, water, methanol, ethanol, 2-propanol, acetone, acetonitrile, DMSO, formic, acetic, trifluoroacetic, methane-, benzene- and *p*-toluenesulfonic, sulfuric, phosphoric, nitric, maleic/fumaric, citric, tartaric, succinic, oxalic, lactic and malic acid (`COUNTER_IONS` in `src/data/preprocessing.py`). Any other fragment gives `out_of_scope_mixture`, or `out_of_scope_element` if it contains an unsupported element (a metal ion next to an organic ligand is never dropped silently). An accepted counter-ion or solvent does not change the status, but it is not removed from the input (see above), so **a salt is not numerically identical to its free form**. Measured on six pairs (free form against salt or solvate; neutral log10 P, cationic log10 P, `ret_wt`): paracetamol / hydrochloride +0.42, −0.04, +0.018; trimethoprim / hydrochloride +0.30, +0.06, +0.045; propranolol / hydrochloride +0.08, −0.01, +0.118; amitriptyline / hydrochloride −0.01, −0.01, +0.061; caffeine / hydrate −0.09, −0.53, +0.015; lidocaine / with sulfuric acid −0.04, −0.84, +0.011. The differences are inside the 90 % interval (±1.53 / ±1.77) but not small against the replicate scatter of the labels (median 0.50); the research implementation behaves the same (`examples/parity_reference_output.csv`, paracetamol hydrochloride). Enter the free form when you have it.
* **Errors.** The code contains no `try`/`except`. Every condition that can be known beforehand is checked before the model is loaded and reported as one line `error: ...` with exit status 1: an input file that does not exist, is not a file, is empty, is not UTF-8 or has no `smiles` column; an `--output` that cannot be written; `--device` other than `cpu`; a weights directory that is incomplete or does not match the pinned SHA-256; no writable cache directory (`PERM_CACHE`, `XDG_CACHE_HOME`). The library raises `ValueError` with the same message (`PermPredictor.startup_problem()` returns it without raising). Every molecule with status `ok` is processed: if its featurisation fails, the run stops with the original traceback instead of hiding the molecule. A network error during the first download (weights, CheMeleon, MoLFormer) is likewise not intercepted.
* **Isotopes** are removed before anything else: `[2H]`, `[3H]` and `[13C]` are predicted as the natural-abundance molecule (identical outputs; an explicit `[2H]` atom would otherwise enter the atom graph as phosphorus).
* **Permanent charges** (quaternary ammonium, pyridinium) count as a cation independent of pH: `ion_kind = base`, and the `cation` head is the relevant one. Betaines are zwitterions.
* **Stereochemistry** is read from the SMILES but the network is nearly insensitive to it: enantiomers differ by at most 0.06 in `log10P_im_neutral` (0.14 in any output) and E/Z isomers by at most 0.17, less than the distillation error and far below the `pi90` half-width. Do not use it to rank stereoisomers.

| `status` | meaning | numeric outputs |
|---|---|---|
| `ok` | passed standardisation and the applicability gate | predicted |
| `invalid_smiles` | not parseable by RDKit; or the string holds anything but printable ASCII without spaces (RDKit would silently cut it at a non-ASCII character or at a space, so `CCÖ` or `CCO ethanol` would be read as another molecule; leading and trailing white space is removed first); or no atoms (e.g. an empty string); or the main fragment has no heavy atom (`[H][H]`) or contains a dummy atom (`*`) | `NaN` |
| `too_large` | main fragment has more than 64 heavy atoms (model limit) | `NaN` |
| `out_of_scope_element` | the main fragment contains an element other than C, N, O, F, P, S, Cl, Br, I (metals, B, Si, Se, As, ...), or no carbon atom at all (water, ammonia, SF₆); or another fragment is not a known counter-ion and contains such an element (a metal complex is not reduced to its ligand). The atom-graph encoder of the network knows exactly these nine elements and reads every other atom as phosphorus | `NaN` (always) |
| `out_of_scope_radical` | the main fragment has an unpaired electron (`[CH3]`, `C[N]C`): valid SMILES, but not a closed-shell molecule, and usually a typo | `NaN` (always) |
| `out_of_scope_mixture` | another fragment is neither the main molecule again nor a known counter-ion or solvent (two different organic molecules, an unusual counter-ion), or the fragment with most heavy atoms is not the one the network sees | `NaN` (always) |
| `out_of_scope_acid` | dominant state at pH 7.4 carries a net negative charge (`perm-1-gate`) | `NaN` (default) |
| `out_of_scope_zwitterion` | dominant state at pH 7.4 is a zwitterion (`perm-1-gate`) | `NaN` (default) |

`--keep-out-of-scope` (API: `keep_out_of_scope=True`) returns the raw network values for acids and zwitterions together with the out-of-scope status. Those values are outside the validated domain; do not interpret them. The option does not apply to `out_of_scope_element`, `out_of_scope_radical` and `out_of_scope_mixture`: the network cannot represent those inputs.

## Output (19 columns, in this order; contract v1.1)

`id, smiles, status, ion_kind, log10P_im_neutral, pi90_lo_log10P_im_neutral, pi90_hi_log10P_im_neutral, log10P_im_cation, pi90_lo_log10P_im_cation, pi90_hi_log10P_im_cation, q, retention_proxy, ret_tolc, ret_wt, n_members, model_version, q_set90, ret_tolc_set90, ret_wt_set90`

The first 16 columns are unchanged since v1.0 (values bit-for-bit identical); v1.1 only appends the three `*_set90` columns.

| column | definition |
|---|---|
| `ion_kind` | charge class of the dominant microspecies at pH 7.4 from `dimorphite_dl==2.1.0` with the phenol correction described in `applicability_domain.md`: `none`, `base`, `acid`, `zwitterion` (empty when the status is not `ok` or an acid/zwitterion rejection by the gate) |
| `log10P_im_neutral`, `log10P_im_cation` | decimal logarithm of the inner-membrane permeability coefficient P (cm/s) from the Martini 3 replica-exchange umbrella sampling (REUS) protocol, for the simulated neutral and cationic form. Both are always reported for in-scope rows; `ion_kind` tells which form dominates at pH 7.4 (`base` → cation). Labels are simulations, not measurements. |
| `pi90_lo_*`, `pi90_hi_*` | prediction interval, constant half-width in log10P: **1.53** (neutral), **1.77** (cation). Derived from cross-validation of the reference `Perm-1` route (empirical coverage across scaffold folds 86–94 %); identical for every molecule; **not re-estimated for `perm-1-mono`** |
| `q` | probability-scale output for efflux sensitivity from the S3 *E. coli* retention panel (Le Goff et al., 2025) |
| `retention_proxy` | `1 − q` |
| `ret_tolc`, `ret_wt` | probability-scale retention outputs for ΔtolC and wild-type *E. coli* from the same panel. Platt calibration of the reference route is baked into `perm-1-mono` by distillation (no calibration step at inference) |
| `n_members` | `1` (single distilled network; the reference `Perm-1` uses an ensemble of 5) |
| `model_version` | `perm-1.0-mono` |
| `q_set90`, `ret_tolc_set90`, `ret_wt_set90` | 90 % decision for the S3 output (new in v1.1): `positive`, `negative` or `uncertain`; empty when the output is empty (never `uncertain` by default). The S3 labels are binary (0/1), so a numeric interval is not defined for them. Mondrian (class-conditional) conformal prediction on the output `p`: `negative` if `p < low`, `positive` if `p > high`, `uncertain` if `low ≤ p ≤ high` (the cut points themselves are `uncertain`). Cut points per task are in `configs/calibration.json` (`s3_sets90`): `q` 0.341 / 0.661, `ret_tolc` 0.298 / 0.654, `ret_wt` 0.129 / 0.429. At least 90 % coverage **separately for each true class** on the out-of-fold pool of the reference route; `uncertain` means that neither class can be excluded at the 90 % level (it is not a mean, an interval or a probability). `positive` means `q = 1` (efflux-sensitive) for `q_set90` and label 1 (retained) for `ret_tolc_set90` and `ret_wt_set90`. Calibrated on the reference route and transferred to `perm-1-mono`; transfer audit on a pilot student in `telplex/perm` `cards/card_retention.md` |

The SHA-256 of the weights used is stored in the checkpoint's `model_index.json` and written to `<output>.meta.json` by the CLI. The exact S3 label definitions (thresholds, units) are those of the source panel; see `SOURCES.md` in `telplex/perm-bench`.

## Not part of v1

Other membrane systems, outer-membrane/porin permeability, G(z) profiles, energy barriers, pKa/cLogD, MIC or activity prediction, embeddings. `perm-1-mono` has no supported embedding-extraction interface in v1.0.

## Runtime dependencies that are *inputs* of the network

`perm-1-mono` consumes frozen third-party encoders computed at inference time: CheMeleon (MIT), Uni-Mol v1 (MIT) and MoLFormer-XL-both-10pct (Apache-2.0). They are **not** contained in the released weights and are downloaded from their official sources on first use (pinned in `configs/models.yaml`); see `licensing.md`. MoLFormer is loaded with `trust_remote_code=True` at a pinned commit.

## Numerics

fp32 on CPU. Parity with the research implementation: all float outputs within `atol = 1e-4` and identical statuses/gate decisions for 35 of 36 molecules (`examples/parity_input.csv` against `examples/parity_reference_output.csv`; since v1.1 the file also carries the three `*_set90` columns, derived from the reference values with the cut points of `configs/calibration.json`: identical decisions for every row with the same status, the closest score is 0.0006 from a cut point, more than `atol`). The 36th, paracetamol hydrochloride, is `ok` here and `out_of_scope_acid` in the research implementation because of the phenol correction of the gate; its numbers still match the raw reference values. Results do not depend on the number of threads beyond floating-point noise.
