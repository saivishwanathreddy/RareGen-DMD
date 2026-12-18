# RareGen-DMD v2 (real-data pipeline, work in progress)

Status: **data audit + cleaned copies + target feasibility only. No generator has been trained. No results, no paper.**

- `legacy_v1_unmodified/` — byte-for-byte copy of the original project (reference only; nothing changed).
- `data/raw/` — supplied files, unmodified (sha256 in `reports/RAW_MANIFEST.tsv`).
- `data/cleaned/` — documented cleaned copies (`CLEANING_LOG.md`); no imputation, no rows dropped.
- `data/reference/` — ClinVar variant-level reference table (never patient rows) + excluded multi-gene list.
- `splits/` — frozen folds go here (not created yet: awaiting decisions in the first-deliverable report).
- `models/`, `outputs/`, `evaluation/` — empty until the modelling step is approved.
- `reports/DATA_AUDIT.md` — the audit; `reports/*.json` — machine-readable numbers.

Reproduce (in order): `python scripts/01_audit_and_clean.py && python scripts/03_clean_under2_and_provenance.py && python scripts/02_target_feasibility.py`

Privacy: `data/raw/original_sources/under2/` and `data/restricted/` contain hospital Patient No and dates. Never publish or commit them.
(needs pandas, numpy, scipy, scikit-learn, openpyxl; versions are recorded in `reports/target_feasibility.json`).

## Status update
- Frozen: `protocol/frozen_protocol.yaml`, `protocol/FREEZE_MANIFEST.json`, `splits/D{1,2,3}_splits.csv` (read-only; verified by `scripts/05_verify_freeze.py`).
- Code: `raregen/` (v2 package) and `scripts/10-13`. See `reports/CODE_AUDIT.md` and `RUN_ON_WINDOWS.md`.
- No model has been trained and no result exists yet.
