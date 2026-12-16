# PERM: Inner-Membrane Permeability and Retention for *E. coli* from SMILES (CPU Inference)

PERM predicts, from a SMILES string, how well a small molecule crosses the **Gram-negative inner membrane** (simulated permeability, Martini 3 REUS protocol) and how strongly it is **retained** by *E. coli* (S3 panel outputs). This repository contains the public inference stack for the released network **`perm-1-mono`**: a single 115.4 M-parameter model distilled from the reference `Perm-1` route. It runs on **CPU in fp32**; no GPU is needed.

> **Status: v1.1 research preview.** Released by the Teleoplexis research group (students, non-commercial). Read "What PERM Predicts" and "How Far to Trust the Predictions" before using any number from this tool.

## Environment Installation

```bash
conda env create -f environment.yml

conda activate perm
```

`environment.yml` pins every package that influences the numbers (Python 3.13, `torch==2.13.0+cpu` from the CPU wheel index, RDKit 2026.9.2, `dimorphite_dl==2.1.0`, `chemprop==2.3.1`, `unimol_tools==0.1.6`, `transformers==5.24.0`). No CUDA or Triton is installed. **Do not change the RDKit version**: conformer-ensemble features differ between RDKit patch releases (a 2026.09.1 vs 2026.09.2 comparison moved outputs of flexible amines by up to 8·10⁻²), so a different version gives different predictions.

## Model Weights Download

The weights (466 MB, CC BY-NC 4.0) are hosted on Hugging Face ([`telplex/perm`](https://huggingface.co/telplex/perm)) and pinned by commit and SHA-256 in `configs/models.yaml`:

```bash
python scripts/download_weights.py
```

They are also downloaded automatically on first use. Evaluation data and all result tables are in [`telplex/perm-bench`](https://huggingface.co/datasets/telplex/perm-bench) (start with `RESULTS.md`).

The network consumes embeddings from three frozen third-party encoders, which are downloaded from their official sources on first use (versions and checksums in `configs/models.yaml`) and are **not redistributed** here; `perm-1-mono` cannot be used without them.

| Encoder | License | Disk |
|---|---|---|
| CheMeleon | MIT | ~34 MB in `PERM_CACHE` |
| Uni-Mol v1 | MIT | ~190 MB inside the `unimol_tools` package |
| MoLFormer-XL-both-10pct | Apache-2.0 | Hugging Face cache |

The first run therefore needs network access and about 0.5 GB of disk. Where the home directory is read-only (containers, some clusters) set `PERM_CACHE` (CheMeleon and library logs; default `$XDG_CACHE_HOME/perm`, `~/.cache/perm`, then a per-user directory in the temporary folder), `HF_HOME` (MoLFormer) and, if the `unimol_tools` package directory is read-only, `UNIMOL_WEIGHT_DIR` (an upstream variable); `--weights-dir` points to the network weights. The working directory is never written to. **Security note:** MoLFormer is loaded with `trust_remote_code=True`, i.e. Python code shipped in that Hugging Face repository is executed. The revision is pinned to a commit hash in `configs/models.yaml`; review it before running in a sensitive environment.

## Repository Structure

```
perm/
├── predict.py                    # Command-line tool: SMILES in, 19-column table out
├── environment.yml               # Pinned conda environment (CPU only)
├── configs/
│   └── models.yaml               # Pins Hugging Face revisions and the SHA-256 of the weights
├── src/
│   ├── inference.py              # PermPredictor: SMILES -> gate -> features -> network -> table
│   ├── gate.py                   # perm-1-gate: protonation at pH 7.4 and applicability domain
│   ├── calibration.py            # Constant 90 % prediction intervals
│   ├── data/                     # Standardisation, RDKit features, atom graph, frozen encoders
│   ├── model/                    # perm-1-mono network (architecture.py, layers.py, heads.py)
│   └── utils/                    # Weight loading and SHA-256 check, CPU settings, input validation
├── scripts/
│   ├── download_weights.py       # Download the pinned weights and verify them
│   ├── predict.sh                # Wrapper around predict.py
│   └── benchmark.sh              # CPU throughput and memory (uses benchmarks/throughput.py)
├── benchmarks/                   # Throughput script and the measurements quoted below
├── examples/                     # Example inputs and outputs, out-of-scope and invalid inputs, reference outputs
├── docs/                         # Model contract, applicability domain, parity, external validation, licensing, data policy
├── reproducibility/              # Scripts and numeric results behind the 90 % decisions of contract v1.1 (inputs are research data, not redistributed)
├── CITATION.cff
└── LICENSE
```

## Usage

```bash
# one molecule
python predict.py --smiles "COc1cc(Cc2cnc(N)nc2N)cc(OC)c1OC"

# a CSV with a `smiles` column (optional `id`)
python predict.py --input examples/molecules.csv --output results/predictions.csv --num-threads 8
```

| Option | Meaning |
|---|---|
| `--smiles` / `--input` | one SMILES, or a CSV with a `smiles` column and an optional `id` column (UTF-8, with or without BOM; any letter case of the column names; ids stay text, `007` stays `007`) |
| `--output` | output CSV; without it the table is printed. A `<output>.meta.json` is written next to it (model version, weights SHA-256, status counts, seconds, threads) |
| `--num-threads` | CPU threads (default: the smaller of 8 and the CPUs available; results do not depend on it beyond floating-point noise) |
| `--keep-out-of-scope` | also return the raw network values for acids and zwitterions (outside the validated domain; flagged by `status`) |
| `--weights-dir` | local directory with the weights (default: the pinned download); its SHA-256 is verified |

`examples/` holds an input of 18 drugs (`molecules.csv`) and the corresponding output (`example_predictions.csv`), a file with out-of-scope and invalid inputs (`out_of_scope_and_invalid.csv`), and the 36-molecule input (`parity_input.csv`) with the outputs of the research implementation (`parity_reference_output.csv`). At release the stack reproduced these outputs with all values within 1·10⁻⁴ (1 and N threads) and identical gate decisions, except for one deliberate difference (paracetamol hydrochloride, see `docs/distillation_parity.md`). It is also usable as a library: `from src.inference import PermPredictor`.

**Output** (19 columns, in this order; row order and ids are preserved; full contract in `docs/model_contract.md`; the first 16 columns are unchanged since v1.0, v1.1 appends the three `*_set90` decision columns):
`id, smiles, status, ion_kind, log10P_im_neutral, pi90_lo_log10P_im_neutral, pi90_hi_log10P_im_neutral, log10P_im_cation, pi90_lo_log10P_im_cation, pi90_hi_log10P_im_cation, q, retention_proxy, ret_tolc, ret_wt, n_members, model_version, q_set90, ret_tolc_set90, ret_wt_set90`.

## What PERM Predicts

| output | meaning |
|---|---|
| `log10P_im_neutral`, `log10P_im_cation` | log10 of the inner-membrane permeability coefficient (cm/s) from the simulation protocol, for the neutral and cationic form |
| `pi90_lo_*`, `pi90_hi_*` | 90 % prediction interval, constant half-width 1.53 (neutral) / 1.77 (cation) log10 units |
| `q`, `retention_proxy` (= 1 − q) | efflux-sensitivity output on the S3 retention panel |
| `ret_tolc`, `ret_wt` | retention outputs for ΔtolC and wild-type *E. coli* |
| `q_set90`, `ret_tolc_set90`, `ret_wt_set90` | 90 % decision for each S3 output: `positive`, `negative` or `uncertain` (class-conditional conformal sets; the S3 labels are binary, so there is no numeric interval). `uncertain` means that neither class can be excluded at the 90 % level; it is not an interval or an average. Calibrated on the reference route; see `docs/model_contract.md` |

PERM does **not** predict outer-membrane/porin permeation, MIC, toxicity, efficacy, other organisms, G(z) profiles or pKa. Predictions are **simulation-derived**, not experimental permeabilities.

## Questions PERM Can Answer

| question | where to look | how to read it |
|---|---|---|
| Which of my molecules should cross the *E. coli* inner membrane more readily? | `log10P_im_neutral`, `log10P_im_cation` | Use it to rank molecules, ideally within one chemical series. The absolute value carries a 90 % interval of ±1.53 (neutral) / ±1.77 (cation) log10 units, and the simulated labels themselves scatter by a median 0.50 log10 units between replicate runs (64-compound audit panel). |
| Which form is the relevant one at pH 7.4? | `ion_kind` | `none` → neutral column; `base` → cation column (permanent cations such as quaternary ammonium too). Acids and zwitterions are not predicted. |
| Is the molecule retained by *E. coli*, and does that depend on efflux? | `ret_wt`, `ret_tolc`, `q` (`retention_proxy` = 1 − q) | Probability-scale outputs of the S3 retention panel for wild-type and ΔtolC *E. coli*; `q` is the efflux-sensitivity output. Comparing `ret_tolc` with `ret_wt` of the same molecule is a reading aid, the gap itself is not validated separately. |
| Does this molecule belong to the domain where the numbers mean anything? | `status` | `ok`, or the reason why not (acid, zwitterion, unsupported element, radical, mixture, too large, invalid). See the gate section below. |
| Which molecules of a library of thousands deserve a closer look? | the whole table | CPU only, roughly 0.4–0.7 s per molecule (see CPU Performance). A triage tool for prioritising molecules, not a substitute for measurement. |

What it cannot answer is listed above (MIC, outer membrane and porins, toxicity, efficacy, other organisms, pKa, G(z) profiles) and in `docs/model_contract.md`.

## Where the Numbers Come From

PERM learned from two different kinds of labels and from a teacher model, not from a single measured permeability data set.

1. **Inner-membrane permeability: our own simulations, not assays.** The labels are produced by a coarse-grained molecular-dynamics protocol (Martini 3 force field, replica-exchange umbrella sampling, REUS) on a model of the *E. coli* inner membrane. For every molecule and charge state (neutral, cation) a run yields a free-energy profile G(z) across the membrane and a permeability coefficient, stored as log10 P (cm/s). The reference evaluation of the inner-membrane head covers 1 242 neutral and 646 cationic labelled molecules. `telplex/perm-bench` publishes a 64-compound audit panel with replicate runs (log10 P from −4.05 to 1.78, median replicate SD 0.50, maximum 2.11) and 8 example G(z) profiles; the simulation pipeline and the full corpus stay private.
2. **Retention: a published panel.** The retention outputs (`q`, `ret_tolc`, `ret_wt`) are trained on the *E. coli* retention panel of Le Goff et al., *Scientific Reports* 2025 ([doi:10.1038/s41598-025-10208-6](https://doi.org/10.1038/s41598-025-10208-6)), about 5 400 structures in the evaluation. Their label definitions (thresholds, units) are those of that article; this repository does not restate them and does not redistribute the data (`fold_s3` holds only hashed structure keys and our fold assignment).
3. **From labels to the released network.** The validated reference route `Perm-1` (an ensemble of five Foundation-L networks for permeability, hybrid LR + HGB + RF heads for retention, 5-fold cross-validation) was trained on these labels. `perm-1-mono` is a single 115.4 M-parameter network trained to reproduce that route on a pool of 61 507 molecules (knowledge distillation, so it cannot be better than its teacher; Platt calibration of the retention outputs is baked in). Its inputs are RDKit descriptors and fingerprints, conformer-ensemble features, an atom graph and embeddings of three frozen pretrained encoders (CheMeleon, Uni-Mol v1, MoLFormer-XL).

What follows from this: the permeability numbers are **simulation-derived**, and the network is trained to reproduce them for a few thousand labelled molecules, so it is most reliable for drug-like molecules close to that chemistry (the gate and `docs/applicability_domain.md` describe the limits). The validation tables describe the teacher; the student follows it closely on inner-membrane permeability (r ≈ 0.98–0.99) and less on retention for new scaffolds (r ≈ 0.87–0.92), and no label-based out-of-fold evaluation of the student exists. External checks against measured data (PAMPA, Caco-2, MIC panels) are mixed, and the MIC panels are not independent of the pretraining corpus, which contains ChEMBL and CO-ADD *E. coli* MIC data (`docs/external_validation.md`).

## Applicability Gate (`perm-1-gate`)

Molecules are protonated at pH 7.4 (`dimorphite_dl==2.1.0`, largest fragment), with one correction: a phenol on a ring without electron-withdrawing groups stays neutral (the generic phenol rule of `dimorphite_dl` would ionise paracetamol or morphine). `status` is one of `ok`, `invalid_smiles`, `too_large` (> 64 heavy atoms), `out_of_scope_element` (an element other than C, N, O, F, P, S, Cl, Br, I, or no carbon), `out_of_scope_radical`, `out_of_scope_mixture` (a second molecule or an unusual counter-ion), `out_of_scope_acid`, `out_of_scope_zwitterion`. **Rows that are not `ok` get `NaN` values by default**; `--keep-out-of-scope` returns the raw network values for acids and zwitterions, which are outside the validated domain and must not be interpreted. Counter-ions and solvents (chloride, sodium, acetate, tosylate, water, ...) are accepted and do not change the `status`, but they are **not removed from the input**: the descriptors, fingerprints and the CheMeleon and Uni-Mol embeddings are computed on the whole string (as in the research implementation), so a salt gets different numbers than its free form. Paracetamol gives −2.00 for the neutral log10 P, its hydrochloride −1.58; in six pairs checked (`docs/model_contract.md`) the neutral log10 P moved by −0.09 to +0.42, the cationic one by −0.84 to +0.06 and `ret_wt` by up to +0.12. Enter the free form when you have it. Isotopes are removed, and a metal next to an organic ligand is never dropped silently. The reference gate (`dimorphite_dl` alone) accepted 78 % of drug-like ChEMBL compounds, but far fewer classical antibiotics (many are acids or zwitterions). On the 4 794 ChEMBL compounds of the benchmark the public gate accepts 63.9 % instead of 65.6 %: 160 phenols gained, 244 compounds with boron, silicon, selenium or no carbon lost; these differences are not part of the published scores. Borderline pKa cases depend on the pinned `dimorphite_dl` version. Details: `docs/applicability_domain.md`, `docs/model_contract.md`.

## How Far to Trust the Predictions

**Uncertainty.** The `pi90` interval is a **constant half-width** taken from the cross-validation of the reference `Perm-1` route (empirical coverage 86–94 % across scaffold folds). It is the same for every molecule and was **not re-estimated for `perm-1-mono`**. It does not widen for unusual structures.

**Distillation.** `perm-1-mono` reproduces the reference route closely on inner-membrane permeability (Pearson r ≈ 0.98–0.99, MAE ≈ 0.12–0.13 log10 units on 154 in-scope molecules unseen in distillation), and less well on the retention outputs for new scaffolds (r ≈ 0.87–0.92). The validation cards (`cards/` in `telplex/perm` on Hugging Face), including their calibration and screening results, were computed for the **reference** route, not for `perm-1-mono`; no label-based out-of-fold evaluation of the student exists. Full table and limitations: `docs/distillation_parity.md`.

**Results at a glance** (built from the published metric files; all tables with intervals and sources are in [`RESULTS.md` of `telplex/perm-bench`](https://huggingface.co/datasets/telplex/perm-bench/blob/main/RESULTS.md)):

| Check (metric) | Route | PERM | Best other method in the table | Reading |
|---|---|---|---|---|
| Inner membrane, neutral (RMSE log10 P, lower is better) | reference, out-of-fold | 0.940 [0.868; 1.012] | CheMeleon, fine-tuned 0.952 | no clear difference |
| Inner membrane, cation (RMSE log10 P, lower is better) | reference, out-of-fold | 1.055 [0.951; 1.165] | CheMeleon, fine-tuned 1.087 | no clear difference |
| Retention `q` (Brier skill score, higher is better) | reference, out-of-fold | 0.206 [0.179; 0.232] | `ft_fndL` 0.191 | no clear difference |
| Retention `ret_tolc` (Brier skill score, higher is better) | reference, out-of-fold | 0.443 [0.422; 0.462] | XGBoost on descriptors + fingerprints + Perm-1 embedding 0.464 | baseline better |
| Retention `ret_wt` (Brier skill score, higher is better) | reference, out-of-fold | 0.295 [0.272; 0.317] | XGBoost on descriptors + fingerprints + Perm-1 embedding 0.285 | no clear difference |
| PAMPA (AUROC, higher is better) | perm-1-mono | 0.586 [0.534; 0.639] | −TPSA (no fitting) 0.661 | baseline better |
| Caco-2 (Spearman, higher is better) | perm-1-mono | 0.165 | −TPSA (no fitting) 0.563 | baseline higher (no interval in file) |
| MIC panel, *Escherichia coli* (concordance C of `ret_wt`, higher is better) | perm-1-mono | 0.558 [0.543; 0.575] | 7-feature eNTRy-like score 0.589 | baseline better |
| MIC panel, *Pseudomonas aeruginosa* (concordance C of `ret_wt`, higher is better) | perm-1-mono | 0.555 [0.535; 0.577] | 7-feature eNTRy-like score 0.573 | no clear difference |
| MIC panel, *Klebsiella pneumoniae* (concordance C of `ret_wt`, higher is better) | perm-1-mono | 0.537 [0.517; 0.557] | 7-feature eNTRy-like score 0.582 | baseline better |
| MIC panel, *Acinetobacter baumannii* (concordance C of `ret_wt`, higher is better) | perm-1-mono | 0.572 [0.540; 0.603] | 7-feature eNTRy-like score 0.655 | baseline better |

*Reference* rows describe the reference route `Perm-1`, **not** the released `perm-1-mono`; *perm-1-mono* rows are checks of the released network. Intervals are 95 % cluster-bootstrap intervals. The best other method is chosen after seeing the results, so the comparison favours the baseline; a difference whose interval includes 0 is not claimed as an advantage. Full tables and sources: [`RESULTS.md` in `telplex/perm-bench`](https://huggingface.co/datasets/telplex/perm-bench/blob/main/RESULTS.md).

**External checks are mixed** (`docs/external_validation.md`): on PAMPA, the inner-membrane output (AUROC 0.586) does *not* beat a plain −TPSA score (0.661) or a model trained on the same MD labels (0.625); `ret_wt` is not better than simple baselines on Gram-negative MIC panels (C 0.54–0.61). The simulated labels have not been confirmed by independent measurements. Treat outputs as simulation-derived hypotheses for prioritisation, not as measured permeability, MIC or efficacy.

## CPU Performance

Measured end-to-end (SMILES in, table out; gate included; weights and encoders already cached) on 154 drug-like in-scope molecules, best of 2 runs after a warm-up, effort 1/4, fp32. Hardware: AMD EPYC 7702 64-Core Processor (256 logical CPUs; whole-node interactive allocation, other processes of the same allocation were running, load average about 14), torch 2.13.0+cpu, RDKit 2026.09.2, 2026-12-03.

| threads | molecules/s | s/molecule | features + conformers (s) | frozen encoders (s) | network (s) | peak RAM (GB) |
|---|---|---|---|---|---|---|
| 1 | 0.42 | 2.37 | 72 | 79 | 226 | 3.0 |
| 4 | 0.81 | 1.24 | 72 | 35 | 92 | 3.0 |
| 8 | 1.06 | 0.94 | 72 | 21 | 51 | 3.0 |
| 16 | 1.35 | 0.74 | 72 | 17 | 27 | 2.9 |

Times in the last three columns are per run of 154 molecules. **Feature generation (RDKit descriptors, ETKDG conformers, MMFF) is single-threaded and constant at about 72 s**, so beyond roughly 8 threads it dominates and throughput saturates: on the machine above this saturates at about 1.4 molecules/s, i.e. 10 000 molecules take roughly 2 hours and 1 million molecules (about 8 days) are not practical with this tool. Other CPUs were not measured. Peak memory is about 3 GB regardless of thread count. These are single-machine wall-clock numbers; reproduce with `scripts/benchmark.sh your.csv 1 8`.

## Data and What Is Not Here

This repository contains no training data, trajectories, simulation pipeline or training/distillation code (Tiered Data Release, `docs/data_policy.md`). The Golden Benchmark (64 audit compounds with replicates, role `label_audit` in v1.0, not an independent test) is published separately as [`telplex/perm-bench`](https://huggingface.co/datasets/telplex/perm-bench). An independent holdout is planned for v1.1.

## Citation

Please cite via `CITATION.cff`. The retention outputs derive from the *E. coli* retention panel of Le Goff et al. (*Scientific Reports*, 2025, [doi:10.1038/s41598-025-10208-6](https://doi.org/10.1038/s41598-025-10208-6)). PERM builds on CheMeleon, Uni-Mol, MoLFormer, Chemprop, RDKit and Dimorphite-DL. Part of the computations were run on the computing infrastructure of **Politechnika Poznańska**; we thank the university for access.

## License

Code: MIT (`LICENSE`). Weights and PERM benchmark materials: CC BY-NC 4.0 (non-commercial). Third-party encoders and data keep their own licences (`docs/licensing.md`).

## Contact

For questions, bug reports and requests for use beyond CC BY-NC 4.0, open an issue at <https://github.com/Komputerowe-Projektowanie-Lekow/perm/issues>.
