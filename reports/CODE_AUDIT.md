# Code audit against the frozen protocol (v1 -> v2)

v1 is preserved unchanged in `legacy_v1_unmodified/`. v2 code lives in `raregen/` and `scripts/`.

| v1 file | Decision | Evidence / reason |
|---|---|---|
| `models/autoencoder.py`, `vae.py`, `diffusion.py`, `clinical_encoder.py`, `genetic_encoder.py` | **Reused byte-identical** in `raregen/models/` | `cmp` identical; only constructor arguments change (hidden 128, latent 16, T = 200, denoiser 128) |
| `models/fusion.py` | **Adapted** -> `raregen/models/fusion2.py` | was hard-wired to (clinical, genetic, image); now N modalities, same layer structure |
| `models/multimodal_model.py` | **Adapted** -> `raregen/models/cg_autoencoder.py` | image encoder/decoder/loss removed |
| `models/image_encoder.py`, `data/dummy/images/`, `processed_images.npy` | **Not ported** | image modality out of scope; nothing else imported them once fusion/model/dataset were adapted |
| `data/preprocess.py` | **Replaced** -> `raregen/preprocessing.py` | v1 fit scalers/encoders on ALL rows, hard-coded the simulated schema (incl. `mri_score_placeholder`); v2 fits on the train role only, with a leakage guard |
| `data/dataset.py`, `data/dummy_data.py` | **Not ported** | simulator + image loader; real frozen datasets are used instead (simulated data stays in `legacy_v1_unmodified/` only) |
| `training/train_*.py` | **Replaced** -> `raregen/generators.py` + `scripts/10_run_experiment.py` | v1 trained full-batch on all rows with no validation set; v2 uses train/val/test roles, early stopping on val, fixed budget |
| `generation/generate_patient.py` | **Replaced** by the frozen decoding rules in `preprocessing.py` | hard-coded 4+1 column layout incl. the MRI placeholder |
| `evaluation/*` | **Re-implemented** -> `raregen/evaluation/` | v1's "real" reference was the simulator output, generators saw the utility test rows, default n_synthetic = 10 |
| `evaluation/model_comparison.py` | **Not ported** | its reference frame was `data/dummy` |
| `real_data_analysis/*` | **Kept in legacy only** | ClinVar 97.6% classifier is a diagnostic (near-circular); Under-2 walking-age fails feasibility |
| `app/app.py` (Streamlit) | **Deferred** | image gallery + old architecture text must be removed; do after results exist |
| `tests/test_data_pipeline.py` | **Replaced** by `scripts/11_selftest.py` and `scripts/05_verify_freeze.py` | old tests asserted image shapes and placeholder columns |
| `config.yaml` | **Replaced** by `protocol/frozen_protocol.yaml` | |

Design consequences worth knowing
- Stages S1 and S3 sample from N(0, I) although their latent is unregularised (as designed in v1). A fitted-Gaussian option exists in code (`latent_sampling="gaussian_fit"`) but is OFF; using it requires a protocol amendment (v1.1).
- Diffusion latents are standardised with train-latent statistics (needed because the legacy DDPM assumes roughly unit-scale data).
- Diffusion training is capped by the frozen `max_epochs = 300` (about 3.3k steps at these sizes); loss curves are saved in `outputs/histories/` so under-training can be seen and reported. Changing the cap = new protocol version.

## What was actually executed in the authoring sandbox
| Item | Executed? |
|---|---|
| Freeze (`04`) + verification (`05`, 31 checks) | yes, all pass |
| Torch-free self-test (`11`, 37 checks: leakage guard fires on a planted leak, roundtrip/decoding rules, harness catches a copy/shuffle) | yes, all pass |
| Analysis path (`13`) on test-fixture data in /tmp | yes (fixtures are not results) |
| `12_verify_run.py` flags an 'ok' row without artefacts | yes |
| `10_run_experiment.py --dry-run` (405 / 1755 planned runs) | yes |
| `generators.py`, `baselines.py`, training loop, real checkpoints | **NO** (compiled only; no torch/SDV/synthcity here) |
| Any trained model, any generated synthetic patient, any metric on a real model | **NONE exist** |
