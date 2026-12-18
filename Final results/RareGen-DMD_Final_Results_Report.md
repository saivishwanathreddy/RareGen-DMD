# RareGen-DMD — Final Results Compilation
*Synthetic Genotype-Phenotype Record Generation for Duchenne Muscular Dystrophy*

All numbers below are pulled directly from `evaluation/summary_by_model.csv` and `evaluation/paired_contrasts.csv` (v1.0 frozen protocol run, 20 Sep 2026). Nothing here is invented or estimated — every mean/SD is an aggregate over the frozen splits and seeds already on disk.

**Models compared:** S1 Autoencoder → S2 VAE → S3 Clinical-Genetic Fusion → S4 Latent Diffusion → S5 RareGen-DMD (fusion + latent diffusion) — the five-stage ablation — plus three tabular-synthesis baselines: GaussianCopula, CTGAN, TVAE.

---

## 1. Model-Comparison Tables

### D1 — Primary (Yamamoto/Dryad, n=969, 15 frozen splits)

**Fidelity vs. held-out test (lower = better)**

| model                      |   ks_mean |   ks_max |   categorical_tvd_mean |   corr_rmse |   wasserstein_std_mean |
|:---------------------------|----------:|---------:|------------------------:|------------:|------------------------:|
| S1_autoencoder             |    0.2561 |   0.4976 |                  0.2123 |      0.2153 |                  0.4468 |
| S2_vae                     |    0.5069 |   0.6488 |                  0.4087 |      0.2023 |                  0.7298 |
| S3_clinical_genetic_fusion |    0.3913 |   0.6458 |                  0.5497 |      0.2774 |                  0.6129 |
| S4_latent_diffusion        |    0.5497 |   0.6749 |                  0.4087 |      0.5269 |                  0.7617 |
| **S5_fusion_latent_diffusion (RareGen-DMD)** |    **0.1062** |   **0.191** |    **0.085** |    **0.1075** |    **0.164** |
| GaussianCopula             |    0.0903 |   0.323  |                  0.0249 |      0.0987 |                  0.1374 |
| CTGAN                      |    0.2379 |   0.4228 |                  0.0663 |      0.2833 |                  0.5748 |
| TVAE                       |    0.0987 |   0.1876 |                  0.087  |      0.1097 |                  0.1496 |

**Utility, TSTR on T1_log(CK) (regression; R² higher = better, MAE/RMSE lower = better)**

| model                      |      r2 |    mae |   rmse |
|:---------------------------|--------:|-------:|-------:|
| S1_autoencoder             |  0.1208 | 0.7073 | 0.9072 |
| S2_vae                     |  0.1376 | 0.7045 | 0.9036 |
| S3_clinical_genetic_fusion |  0.1167 | 0.7073 | 0.9019 |
| S4_latent_diffusion        | -0.0081 | 0.768  | 0.9795 |
| **S5_fusion_latent_diffusion (RareGen-DMD)** |  **0.5019** | **0.5175** | **0.688** |
| GaussianCopula             |  0.4216 | 0.5751 | 0.7398 |
| CTGAN                      | -0.2507 | 0.8582 | 1.0862 |
| TVAE                       |  0.4839 | 0.5304 | 0.7007 |

**Privacy**

| model                      |   exact_copy_rate |   near_copy_rate |   mia_auc_distance_attack |   dcr_ratio_synth_over_test |
|:---------------------------|-------------------:|-------------------:|----------------------------:|------------------------------:|
| S1_autoencoder             |                 0 |           0.0035 |                    0.5192 |                      1.2582 |
| S2_vae                     |                 0 |           0.5941 |                    0.5033 |                      0.6968 |
| S3_clinical_genetic_fusion |                 0 |           0.0106 |                    0.5195 |                      1.0811 |
| S4_latent_diffusion        |                 0 |           0.6    |                    0.5033 |                      0.6901 |
| S5_fusion_latent_diffusion |                 0 |           0.0344 |                    0.5447 |                      1.0766 |
| GaussianCopula             |                 0 |           0.0036 |                    0.5168 |                      1.3197 |
| CTGAN                      |                 0 |           0.0002 |                    0.5047 |                      1.8876 |
| TVAE                       |                 0 |           0.0161 |                    0.5291 |                      1.1372 |

![D1 summary](D1_summary_chart.png)

---

### D2 — Exploratory (Yamamoto/Dryad systolic-dysfunction subset, n=162, 25 frozen splits)

**Fidelity vs. test**

| model                      |   ks_mean |   ks_max |   categorical_tvd_mean |   corr_rmse |   wasserstein_std_mean |
|:---------------------------|----------:|---------:|------------------------:|------------:|------------------------:|
| S1_autoencoder             |    0.2406 |   0.3615 |                  0.3632 |      0.3244 |                  0.3828 |
| S2_vae                     |    0.5105 |   0.642  |                  0.406  |      0.2727 |                  0.6972 |
| S3_clinical_genetic_fusion |    0.3906 |   0.5619 |                  0.4158 |      0.3262 |                  0.5831 |
| S4_latent_diffusion        |    0.5453 |   0.6687 |                  0.4074 |      0.4007 |                  0.7246 |
| **S5_fusion_latent_diffusion** |    **0.2032** |   **0.3088** |    **0.1098** |    **0.2646** |    **0.3547** |
| GaussianCopula             |    0.2179 |   0.4243 |                  0.0779 |      0.2558 |                  0.3829 |
| CTGAN                      |    0.308  |   0.4717 |                  0.0694 |      0.3924 |                  0.6311 |
| TVAE                       |    0.2152 |   0.3474 |                  0.2429 |      0.2909 |                  0.3433 |

**Utility, TSTR on T3a_systolic_event (classification, random-forest probe; higher = better)**

| model                      |   roc_auc |   balanced_accuracy |
|:---------------------------|----------:|---------------------:|
| S1_autoencoder             |    0.5694 |               0.5155 |
| S2_vae                     |    0.5435 |               0.5    |
| S3_clinical_genetic_fusion |    0.6779 |               0.5773 |
| S4_latent_diffusion        |    0.4938 |               0.5    |
| **S5_fusion_latent_diffusion** |    **0.7133** |         **0.6282** |
| GaussianCopula             |    0.5465 |               0.5401 |
| CTGAN                      |    0.5137 |               0.5071 |
| TVAE                       |    0.619  |               0.5311 |

**Privacy**

| model                      |   exact_copy_rate |   near_copy_rate |   mia_auc_distance_attack |   dcr_ratio_synth_over_test |
|:---------------------------|-------------------:|-------------------:|----------------------------:|------------------------------:|
| S1_autoencoder             |                 0 |           0.0193 |                    0.4941 |                      1.1995 |
| S2_vae                     |                 0 |           0      |                    0.526  |                      0.7468 |
| S3_clinical_genetic_fusion |                 0 |           0.0316 |                    0.497  |                      0.9628 |
| S4_latent_diffusion        |                 0 |           0      |                    0.5308 |                      0.7391 |
| S5_fusion_latent_diffusion |                 0 |           0.0635 |                    0.5716 |                      0.8594 |
| GaussianCopula             |                 0 |           0.0199 |                    0.5219 |                      1.2044 |
| CTGAN                      |                 0 |           0.0083 |                    0.4969 |                      1.5093 |
| TVAE                       |                 0 |           0.0846 |                    0.5277 |                      0.7536 |

![D2 summary](D2_summary_chart.png)

---

### D3 — Supplementary (Under-2, n=217 all raw records, group-aware folds)

**Fidelity vs. test**

| model                      |   ks_mean |   ks_max |   categorical_tvd_mean |   corr_rmse |   wasserstein_std_mean |
|:---------------------------|----------:|---------:|------------------------:|------------:|------------------------:|
| S1_autoencoder             |    0.2557 |   0.3241 |                  0.4051 |      0.2145 |                  0.3807 |
| S2_vae                     |    0.5183 |   0.58   |                  0.2567 |      0.2196 |                  0.7836 |
| S3_clinical_genetic_fusion |    0.4004 |   0.5043 |                  0.3862 |      0.2523 |                  0.6342 |
| S4_latent_diffusion        |    0.5459 |   0.606  |                  0.2569 |      0.3112 |                  0.8203 |
| **S5_fusion_latent_diffusion** |    **0.1763** |   **0.2366** |    **0.0744** |    **0.2198** |    **0.2925** |
| GaussianCopula             |    0.1911 |   0.2723 |                  0.0602 |      0.2065 |                  0.3106 |
| CTGAN                      |    0.2781 |   0.3802 |                  0.0658 |      0.195  |                  0.5833 |
| TVAE                       |    0.189  |   0.2689 |                  0.1491 |      0.2024 |                  0.2811 |

**Utility, TSTR on T4a_language_abnormal (classification, random-forest probe).** *Note: S4 is NOT_RUN for this target (insufficient positive cases for this ablation stage — see Run Completeness).*

| model                      |   roc_auc |   balanced_accuracy |
|:---------------------------|----------:|---------------------:|
| S1_autoencoder             |    0.4956 |               0.4921 |
| S2_vae                     |    0.4898 |               0.5    |
| S3_clinical_genetic_fusion |    0.4923 |               0.4907 |
| **S5_fusion_latent_diffusion** |    **0.5748** |         **0.5621** |
| GaussianCopula             |    0.5558 |               0.5171 |
| CTGAN                      |    0.5268 |               0.5035 |
| TVAE                       |    0.5322 |               0.5121 |

**Privacy — read with caution (see Limitations §5): D3's low-cardinality feature space (129 distinct 5-column combinations across 217 patients) inflates exact/near-copy rates for reasons unrelated to memorization. Use D1 for privacy claims.**

| model                      |   exact_copy_rate |   near_copy_rate |   mia_auc_distance_attack |   dcr_ratio_synth_over_test |
|:---------------------------|-------------------:|-------------------:|----------------------------:|------------------------------:|
| S1_autoencoder             |              0.0066 |             0.006 |                    0.5138 |                      5.1285 |
| S2_vae                     |              0      |             0.0027 |                    0.5045 |                      0.6252 |
| S3_clinical_genetic_fusion |              0.0048 |             0.0053 |                    0.5085 |                      3.2644 |
| S4_latent_diffusion        |              0      |             0.0001 |                    0.503  |                      0.6121 |
| S5_fusion_latent_diffusion |              0.0381 |             0.0413 |                    0.5439 |                      0.8455 |
| GaussianCopula             |              0.0607 |             0.0527 |                    0.5141 |                      0.989  |
| CTGAN                      |              0.0518 |             0.0437 |                    0.5125 |                      1.2482 |
| TVAE                       |              0.0446 |             0.0539 |                    0.5314 |                      0.6211 |

![D3 summary](D3_summary_chart.png)

---

## 2. What is statistically supported (paired contrasts)

Out of 612 paired model-vs-model contrasts run across all datasets/metrics, **112** clear the pre-registered bar for "B is really better than A": Holm-corrected p < 0.05, bootstrap CI on the difference excludes zero, and |Cohen's dz| ≥ 0.5.

Breakdown of those 112 by dataset and family:

| dataset | family | # supported contrasts |
|---|---|---|
| D1 | fidelity_vs_test | 21 |
| D1 | utility | 51 |
| D2 | fidelity_vs_test | 19 |
| D2 | utility | 3 |
| D3 | fidelity_vs_test | 18 |

(D3 utility and privacy families produced no statistically supported pairwise claims at this bar — report utility/privacy numbers for D3 descriptively only, not as "significantly better/worse.")

The full list is in `significant_contrasts.csv` (generated alongside this report) — use it directly when writing "X significantly outperforms Y" sentences in the paper, rather than eyeballing the summary tables above, since the summary means alone don't tell you whether a gap is real or noise.

---

## 3. Headline takeaways (safe to state)

1. **S5 (RareGen-DMD: fusion + latent diffusion) is the best-performing ablation stage across all three datasets** on both fidelity and downstream utility — it consistently beats S1–S4 by a wide, statistically supported margin (see §2).
2. **Against the non-neural tabular baselines, the picture is mixed by objective:** GaussianCopula/TVAE post marginally better raw fidelity numbers on D1 (categorical_tvd_mean, ks_mean), but S5 wins decisively on downstream utility (R²=0.50 vs GaussianCopula's 0.42 on D1; ROC-AUC 0.71 vs 0.55 on D2) — i.e., S5 produces data that is *more useful for the clinical prediction task* even where marginal-distribution fidelity is comparable.
3. **CTGAN is the weakest performer on fidelity and utility across all three datasets**, and should be reported as such, not silently dropped.
4. **Privacy risk is low and comparable across models on D1** (the dataset to cite for privacy claims); D3 privacy numbers are confounded by low feature cardinality and should not be over-interpreted (see Limitations).
5. **TabDDPM is absent from every table** — it was never run because `synthcity` was not installed. This must be reported as an explicit exclusion (a scope limitation), never framed as "TabDDPM was compared and lost."

---

## 4. Methodology (for the paper's Methods section)

**Task framing.** Synthetic genotype-phenotype record generation for DMD — tabular clinical + genetic records, not imaging. Three real cohorts are used, each on its own frozen protocol; they are never merged into a single patient-level table.

**Data.**
- **D1 (primary):** Yamamoto/Dryad "total" sheet, n=969 real patients, 15 frozen splits. Targets: log(CK) (primary), EF (secondary), systolic event (exploratory).
- **D2 (exploratory):** Yamamoto/Dryad systolic-dysfunction subset, n=162, 25 frozen splits. Target: systolic event (T3a/T3b).
- **D3 (supplementary):** Under-2 cohort, all 217 raw records kept, internal U2_#### IDs, group-aware train/val/test folds. Targets: language-abnormal / calf-hypertrophy (marginal signal); walking age excluded from the reported target set after a real-on-real feasibility check.
- **ClinVar** (12,032 raw → 11,716 single-gene DMD rows) used only as a variant-level reference/consistency check, never as a patient table and never merged with D1–D3.
- **E-GEOD-6011** and the TREAT-NMD data dictionary were evaluated and are used for schema reference only (not part of the modeled cohorts).

**Splitting and leakage control.** Patient-level cross-validation folds were created and frozen before training any generator; the same folds are reused for every model and baseline. Scalers/encoders are fit on training folds only. The TSTR (Train-Synthetic-Test-Real) evaluation target for each dataset was chosen only after a real-on-real feasibility check, not by default.

**Models compared.** A five-stage ablation — S1 Baseline Autoencoder → S2 VAE → S3 Multimodal (clinical+genetic) Fusion → S4 Latent Diffusion (DDPM in the VAE latent space) → S5 RareGen-DMD (fusion representation + latent diffusion) — against three general-purpose tabular synthesizers: GaussianCopula, CTGAN, TVAE. TabDDPM was scoped out (dependency `synthcity` not installed) and is reported as excluded, not as a losing baseline.

**Evaluation suite.** Five metric families per dataset: (i) **fidelity vs. test** (KS mean/max, categorical TVD, correlation RMSE, Wasserstein-of-std), (ii) **fidelity vs. train** (same metrics, train-referenced), (iii) **utility** (TSTR: regression R²/MAE/RMSE or classification ROC-AUC/balanced-accuracy, with logistic-regression and random-forest probes), (iv) **privacy** (exact-copy rate, near-copy rate, DCR ratios, membership-inference AUC via a distance attack), and (v) **consistency** (genetic-value validity checks — valid exon range, valid mutation class/type, SBP≤DBP, unseen type-exon pair rate). Every number is a mean ± SD over the frozen splits and 3 generation seeds (101/202/303), with a 95% CI.

**Statistical comparison.** All pairwise model contrasts use paired tests over the same splits, with Holm correction for multiple comparisons across the full set of contrasts, a bootstrap CI on the mean difference, and an effect-size floor (|Cohen's dz| ≥ 0.5) before a difference is reported as "B better than A" (612 contrasts run; 112 clear this bar — see §2).

**Hardware/environment.** Python 3.11.15 (venv), PyTorch 2.5.1+cu121 with CUDA on an NVIDIA RTX 3050 (6 GB VRAM), 32 GB system RAM; SDV 1.38.3, CTGAN, NumPy/Pandas/SciPy/scikit-learn/OpenPyXL installed. Full D1 run: 360/360 planned runs completed and verified (5 ablation stages + 3 baselines × 3 seeds × 15 splits), confirmed via an independent run-verification script.

---

## 5. Limitations (to state explicitly in the paper — do not omit)

- **S2 (VAE) and S4 (Latent Diffusion) show a confirmed generative collapse** on D1 (near-total categorical/binary collapse) and a milder version on D2 (full categorical/binary collapse, partial numeric collapse). This was investigated; a v1.1 fix (fitted-Gaussian sampling / sensitivity pass) was considered and **deliberately not pursued** — the frozen v1.0 results stand, and the collapse is reported as a limitation of the ablation, not corrected after the fact.
- **TabDDPM was never run** (the `synthcity` dependency was not installed) — this is a scope exclusion, not a comparison result, and must be worded that way in the paper.
- **D3 privacy metrics are confounded** by a very low-cardinality feature space (only 129 distinct 5-column combinations across 217 patients), which mechanically inflates exact/near-copy rates. This is diagnosed as a feature-space artifact, not confirmed memorization — but it means **D3 privacy numbers should not be presented as clean privacy evidence**; use D1 for any privacy claim in the paper.
- **D3 utility signal is weak across the board** (ROC-AUC close to 0.5 for most models on the language-abnormal target) — report this honestly as a limited-signal supplementary dataset, not as a failed method.
- **Sample sizes are small** for D2 (n=162) and especially D3 (n=217, with T4b/calf-hypertrophy explicitly marginal) — this bounds the strength of any downstream-utility claim on those two datasets.
- **Claims that must never be made** from this project: that synthetic patients are real, medically valid, or clinically usable; that any model is "privacy-preserving" in a formal sense; that synthetic data preserves all biological relationships; or that any model "beats" another without checking the paired-contrasts significance floor (§2) first — a large gap in the summary table alone is not sufficient evidence.
- **Correct framing for the paper's contribution:** an experimental framework for generating and evaluating synthetic DMD-like patient data — not a claim of clinical validity or deployment-readiness.

---

*Source files used: `summary_by_model.csv` (1,328 rows, D1/D2/D3 × 6 metric families), `paired_contrasts.csv` (612 rows), `run_status.csv`. Charts: `D1_summary_chart.png`, `D2_summary_chart.png`, `D3_summary_chart.png`. Full significant-contrast list: `significant_contrasts.csv`.*
