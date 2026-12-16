# Licensing

| Material | License |
|---|---|
| Source code in this repository | MIT (`LICENSE`) |
| Model weights `perm-1-mono` (`telplex/perm` on Hugging Face) | CC BY-NC 4.0 — non-commercial use; other uses need separate permission from the rights holders |
| PERM materials in the Golden Benchmark (`telplex/perm-bench`) | CC BY-NC 4.0 |
| Third-party data | their own licenses (below, and in `SOURCES.md` of `telplex/perm-bench`) |

## Third-party data

| Source | Use in PERM | License |
|---|---|---|
| *E. coli* retention panel (S3): Le Goff et al., *Scientific Reports* 2025, [doi:10.1038/s41598-025-10208-6](https://doi.org/10.1038/s41598-025-10208-6) | retention labels; `telplex/perm-bench` holds only hashed structure keys and our own fold assignment | article: CC BY-NC-ND 4.0 |
| ChEMBL | pretraining data; compound identifiers and, per identifier, the applicability-gate status computed from the structure in `telplex/perm-bench` (the structures themselves are not redistributed) | CC BY-SA 3.0, EMBL-EBI: cite ChEMBL if you use these columns |
| CO-ADD *E. coli* MIC data | pretraining data; not redistributed | source terms |
| TDC `PAMPA_NCATS`, `Caco2_Wang` | external checks; only aggregate metrics are published | source terms |

## Software dependencies

Pinned in `environment.yml`; installed from their own distributions under their own licenses:

| Package | License |
|---|---|
| RDKit 2026.9.2 | BSD-3-Clause |
| dimorphite_dl 2.1.0 (protonation gate) | Apache-2.0 |
| unimol_tools 0.1.6 | MIT |
| chemprop 2.3.1, cuik-molmaker-pin | MIT, Apache-2.0 |
| PyTorch 2.13.0 (CPU), transformers, tokenizers, safetensors, huggingface_hub | BSD-style / Apache-2.0 |
| NumPy, pandas, PyYAML | BSD-3-Clause, MIT |

## Third-party models used as inputs

The released weights do **not** contain or redistribute third-party weights. At inference, however, the network consumes embeddings computed by:

| Encoder | License | Source |
|---|---|---|
| CheMeleon | MIT | https://zenodo.org/records/15460715 |
| Uni-Mol v1 | MIT | https://huggingface.co/dptech/Uni-Mol-Models |
| MoLFormer-XL-both-10pct | Apache-2.0 | https://huggingface.co/ibm-research/MoLFormer-XL-both-10pct |

They are downloaded by the user from the official sources; keep their license notices. The released network was trained on features produced by these encoders and is therefore not usable without them.

Research use is covered; commercial use of the weights, or any use beyond the license, requires a separate agreement — to ask for one, open an issue (see "Contact" in `README.md`).
