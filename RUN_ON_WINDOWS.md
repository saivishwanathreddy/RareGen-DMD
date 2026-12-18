# Running RareGen-DMD v2 on your RTX 3050 laptop

Nothing in `raregen/generators.py`, `raregen/baselines.py` or the training loop of `scripts/10_run_experiment.py` has been executed yet
(the authoring sandbox has no torch/SDV/synthcity). A model counts as trained ONLY after `scripts/12_verify_run.py` says so.

1. Python 3.10-3.12, then `pip install torch --index-url https://download.pytorch.org/whl/cu121`, then `pip install -r requirements-v2.txt`.
2. Confirm the freeze and the torch-free pipeline on YOUR machine (both must print "none" for failures):
   `python scripts/05_verify_freeze.py`   `python scripts/11_selftest.py`
3. Smoke test (1 split, 3 epochs, separate `*_smoke` folders, cannot contaminate real results):
   `python scripts/10_run_experiment.py --smoke`   then   `python scripts/12_verify_run.py --suffix _smoke`
   Expected: 9 runs. Any `NOT_RUN` line names the missing/incompatible library; send me that text. Do not edit the frozen protocol.
4. Time it: open `evaluation_smoke/run_status.csv`, read `fit_seconds`, multiply by the run counts printed by `--dry-run`
   (D1 405 runs, D2 675, D3 675 with all 9 models and 3 generator seeds). Suggested order: D1 neural stages -> D1 baselines -> D2 -> D3.
   `python scripts/10_run_experiment.py --datasets D1 --models S1_autoencoder S2_vae S3_clinical_genetic_fusion S4_latent_diffusion S5_fusion_latent_diffusion`
5. After any run: `python scripts/12_verify_run.py`; then `python scripts/13_analyze.py --results evaluation/results_long.csv --out evaluation`.
6. Never delete `evaluation/run_status.csv` (it makes runs resumable and records failures). Never edit `protocol/` or `splits/` (read-only, hash-checked on every run).
Privacy: `data/raw/original_sources/under2/` and `data/restricted/` hold hospital numbers and dates. Do not publish or commit them.
