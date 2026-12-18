# RareGen-DMD — Project Status (Ground Truth)

This document is kept deliberately precise. Every line below reflects
what was ACTUALLY executed during the most recent reconstruction of
this project (after several sandbox resets), not what was intended or
assumed. Three categories are used throughout, and only these three:

- **EXECUTED AND VERIFIED** — actually run, with a real, checked result.
- **RECONSTRUCTED BUT NOT EXECUTED** — code rewritten faithfully (from
  content authored earlier in this project's development), compiles
  and is structurally verified, but has not itself been run in this
  pass.
- **BLOCKED BY MISSING DATA/DEPENDENCY** — cannot be executed in the
  current environment for a specific, named reason.

## Track A — Synthetic pipeline

| Component | Status |
|---|---|
| `src/data/dummy_data.py` | ✅ EXECUTED AND VERIFIED — reproduces exact frozen calibration counts (Deletion=68/Nonsense=41/Duplication=27/Point=14 at n=150, seed=42) |
| `src/data/preprocess.py` | ✅ EXECUTED AND VERIFIED — exact schema (150,6)/(150,16)/(150,11) |
| `src/data/dataset.py` | ⚠️ RECONSTRUCTED BUT NOT EXECUTED (needs torch) |
| `src/models/*` (8 files) | ⚠️ RECONSTRUCTED BUT NOT EXECUTED — shape flows verified via NumPy simulation using real project dimensions (clinical_dim=5, genetic_dim=15, image_size=32), NOT real torch execution. `diffusion.py`'s schedule math was verified analytically during original development, not re-verified this pass. |
| `src/training/*` (5 trainers) | ⚠️ RECONSTRUCTED BUT NOT EXECUTED — BLOCKED BY MISSING DEPENDENCY (torch unavailable in this sandbox, no internet access to install it). Checkpoint save/load path chain verified consistent by inspection. |
| `src/generation/generate_patient.py` | Mixed: the pure-pandas decode/filter functions (`decode_clinical`, `apply_condition_filter`, etc.) are ✅ EXECUTED AND VERIFIED against real preprocessing artifacts. The 5 `generate_*()` functions themselves are ⚠️ RECONSTRUCTED BUT NOT EXECUTED (need torch + trained weights, neither of which exist). |
| `src/evaluation/*` (6 files) | ✅ EXECUTED AND VERIFIED — all 5 evaluation modules genuinely run, including a self-test that injects a known duplicate and confirms `privacy.py` flags it correctly. |
| `app/app.py` | ⚠️ RECONSTRUCTED, structurally verified — all 6 pages execute without error via a structural test harness (streamlit unavailable in this sandbox, so this is not a real browser test). |
| **Trained model weights** | ❌ **NONE EXIST.** Every `models/{baseline,vae,multimodal,diffusion}/` folder is empty. All 5 models require training on a machine with `torch` installed. |

## Track B — Real-data analyses

| Component | Status |
|---|---|
| `clinvar_pathogenicity.py` (B1) | ✅ **EXECUTED AND VERIFIED** — re-run produced 97.59% accuracy, confusion matrix [[767,6],[29,651]], exactly matching the originally-frozen result |
| `under2_walking_age.py` (B3) | ✅ **EXECUTED AND VERIFIED** — re-run produced MAE=2.38/3.00, R²=-0.058/-0.528, exactly matching the originally-frozen result |
| `yamamoto_cardiac.py` (B2) | ❌ **BLOCKED BY MISSING DATA** — the raw Yamamoto Excel file (with the 5 isoform-disruption columns this analysis needs) was lost during a sandbox reset and has not been recovered. The code is reconstructed faithfully from what was written and executed earlier in this project (documented result at that time: systolic dysfunction model tied baseline accuracy 63.4% but improved event recall from 0%→53%; dilation had too few positive cases to model), but **that result has not been re-verified in this reconstruction and should not be cited as current** until this script is actually re-run against the real file. |

**To unblock B2:** place the original raw `Yamamoto_CIRCVG_database.xlsx`
(the file with `systolic dysfunction`/`dilation` sheets containing
`point63- Dp71` etc. columns — not the cleaned CSV export) at
`data/real/yamamoto/Yamamoto_CIRCVG_database.xlsx`, then run
`python -m src.real_data_analysis.yamamoto_cardiac`.

## Bugs found and fixed during this reconstruction

1. **Namespace collision** (`src/utils.py` vs `src/utils/`) — found and fixed during original build.
2. **Diffusion schedule miscalibration** (`beta_end=0.02` too small for a 100-step schedule) — found and fixed during original build.
3. **Watermark legibility** (text drawn on too-small a canvas) — found and fixed twice during original build.
4. **Hardcoded sandbox-only paths in Track B** — found and fixed during this reconstruction; all three scripts now use `get_path()` and read from `data/real/<source>/`.
5. **Missing `openpyxl` dependency** — found and fixed during this reconstruction; added to `requirements.txt`.
6. **`src/data/__init__.py` containing literal invalid code** (`OK`, a leftover from a rushed shell command) — found by the import check (not the compile check, which cannot catch this class of bug) during this reconstruction, fixed immediately.
7. **Shell brace-expansion failures** (`mkdir -p {a,b,c}` silently creating a literal folder named `{a,b,c`) — this sandbox's `/bin/sh` doesn't support bash brace expansion; found and fixed by switching to explicit `mkdir -p` calls.

## Honest summary

Nothing in this project has been trained. Every claim of "works" for
the deep-learning components means "reconstructed faithfully, compiles,
and is shape/structure-verified" — never "runs successfully," which
requires `torch`, unavailable in every sandbox this project has been
built in. The parts that genuinely don't need `torch` (data generation,
preprocessing, evaluation suite, Track B's ClinVar and Under-2
analyses) have been actually executed, repeatedly, with reproducible
results. Run the commands in `README.md` on your own machine to get
the one thing that couldn't be produced here: real trained models and
real generation results.
