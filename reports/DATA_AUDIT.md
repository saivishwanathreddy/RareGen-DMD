# RareGen-DMD v2 — Real-data audit (step 1)

Generated from `scripts/01_audit_and_clean.py` and `scripts/02_target_feasibility.py`.
Numbers: `reports/data_audit_numbers.json`, `reports/target_feasibility.json`.
Raw files are byte-identical copies (sha256 in `reports/RAW_MANIFEST.tsv`). Nothing here supports a publication claim.

## 1. What each supplied file is

| File | What it actually is | Patient-level? |
|---|---|---|
| `RareGen_DMD_Integrated_Research_Dataset.xlsx` | **Compiled** workbook (not the original Dryad deposit): ClinVar sheets, Dryad_* sheets, E-GEOD-6011, summaries. Its Dryad sheets were later verified identical to the original deposit. | Dryad sheets only |
| `DMD__1_.xlsx` | TREAT-NMD DMD Core Dataset v1.2 **data dictionary** (no patient data). Genetic report items are `DMD variant CNV` / `DMD variant HGVS` (free text). | No |
| `clinvar_download_20260826_043427.tsv` | Raw ClinVar export, 12,032 rows. Every data row ends with a trailing TAB → must be read with `index_col=False` or all columns shift. | No (variant records) |
| `DMD_ClinVar_*.csv/json` | Upstream cleaned exports. Identical to the raw TSV on all 24 raw columns; single-gene file = raw rows with `Gene(s)=='DMD'` (11,716). | No |
| `E-GEOD-6011.csv` | 37 samples × 3 probe intensities, no clinical/genetic metadata. | No, not linkable |
| Raw Under-2 xlsx (received later) | 217 rows × 15 columns, sheet `Sayfa1`; has hospital `Patient No`, birth and exam dates. | Yes (217 rows; 214 distinct Patient No) |
| Original Yamamoto/Dryad xlsx (received later) | 4 sheets (total 969; systolic 162; dilation 162; drug 162). **Cell-for-cell identical** to the workbook's Dryad sheets → provenance resolved. No patient-ID column in the original either. | Rows, no ID |

## 2. Yamamoto/Dryad records (Dryad_Total, n = 969)

| Item | Result |
|---|---|
| Rows / exact duplicate rows / unique full vectors | 969 / 0 / 969 |
| Patient identifier column | **None.** Unique-patient count cannot be established (rows = records). |
| Genetic variables | `exon` (integer 2–75, 53 distinct, one value per row), `mutation_type` (deletion 573, nonsense 163, small_indel 124, duplication 78, splice_site 31). Complete for all rows. |
| Clinical variables | age (4–28 y; 121 rows > 18), s/d-BP, HR, LVDd, LVDs, FS, LAD, IVST, LVPWT, AOD, EF, peak E, peak A, E/A, TMFDT, IVC, CK, aldolase, BNP |
| Missingness (%) | HR 31.4, aldolase 20.5, BNP 19.6, CK 18.2, TMFDT 7.5, peak A/E/A 7.4, peak E 7.2, IVC 6.2, BP 2.9, EF 1.5; age/exon/type/LV dims/FS/LAD/IVST/LVPWT/AOD 0 |
| Paired within a record? | **Yes structurally**: age, exon, type, CK, echo values sit in the same row of one sheet. |
| Complete cases | age+exon+type: 969; +CK: 793 |
| Derived columns | `FS` ≈ (LVDd−LVDs)/LVDd×100 in 99% of rows (median abs. diff 0.026); `E/A` ≈ peakE/peakA in 98.7% of non-missing rows; sbp ≤ dbp violations: 0 |
| Ambiguity | `exon` is a single integer even for deletions/duplications (which span exons). Start/end exons or HGVS are absent → the **reading-frame rule cannot be checked**. |

### Subset sheets (162 rows each): Dryad_Systolic, Dryad_Dilation, Dryad_Drug
- Systolic event 61/101 (37.7%); dilation event 9/153; drug: steroid yes 53, ACEi yes 62, β-blocker yes 59.
- The five isoform columns equal `(exon < k)` in **100%** of rows → deterministic function of exon, not independent data (kept as `derived_*` only).
- **Diagnostic only (not a linkage):** 160/162 systolic, 162/162 dilation and 160/162 drug rows are content-identical to a row of Dryad_Total; systolic and dilation share only 109 Total rows (different subsets). No identifier links them, so they are treated as separate tables.

## 3. ClinVar reference (variant-level only)

| Item | Result |
|---|---|
| Raw rows / unique VariationID / unique Accession | 12,032 / 12,032 / 12,032 |
| Scope | 11,716 single-gene DMD rows kept; 316 multi-gene rows listed in `data/reference/clinvar_excluded_multigene.csv` |
| Rows with SPDI / duplicate SPDI values | 10,175 / **0** |
| Rows without SPDI | 1,541 (mostly large deletions/duplications/CNVs) |
| Same-name pairs (different VariationIDs) | 3 pairs (6 rows), 1 pair with conflicting classification — flagged, kept |
| Compound records | 2 (pipe-joined SPDI / haplotype / “Multiple alleles”) — kept, excluded from single-allele distribution checks |
| Generic “Single allele”, no SPDI (no content key) | 109 — kept, cannot be duplicate-checked. (Earlier “110” = these 109 + the 1 “Multiple alleles” compound record.) |
| Rows removed | **0** |
| Blank molecular consequence | 1,510 |

Deduplication key hierarchy: K1 `VariationID` (record identity) → K2 `Canonical SPDI` (allele identity) → K3 informative `Name` (only when no SPDI). A pair counts as a true duplicate only if K2 matches, or K3 matches and variant type/coordinates agree. No pair met that.

## 4. Under-2 (raw file audited)

| Item | Result |
|---|---|
| Raw rows / distinct Patient No | 217 / 214 (one ID is text: `13050-1`) |
| ID collisions | 3 IDs × 2 rows = 6 rows. `12768`: same birth date and exam date, differs only in CK (15000 vs 16590) → possible duplicate entry. `12850` and `13877`: different birth dates, exam dates and diagnosis ages → likely different children sharing a number. All three unresolved. |
| Identical rows (with or without ID) | 0 |
| **What v1 did** | The 211-row "conservative" file is the raw file **minus all 6 colliding rows** (2 deletion + 4 point-mutation patients). Confirmed by content-matching all 211 rows; order preserved. Point-mutation patients fell from 27 to 23. |
| v2 handling | All 217 rows kept. Internal id `U2_####`; raw Patient No only in `data/restricted/under2_id_map.csv`; birth/exam dates not carried into modelling tables (re-identification risk). Colliding rows share a `patient_group`, so group-aware folds keep them in the same fold. |
| Missingness (%) | consequence 92.2, steroid fields 68.2, carrier mother 60.8, walking age 15.7, CK 8.8, mutation class 0.5 |
| Mutation class | deletion 173, point 27, duplication 16, blank 1; consequence (nonsense 11 / frameshift 6) recorded only for point mutations |
| Age at diagnosis | 0–23 months. It agrees with (exam date − birth date) within 1.5 months for only 36% of rows, so dates are not usable to derive age. |
| Steroid | value is 1 or blank only; blank (no vs unknown) is not recoded |

## 5. Target feasibility (real-on-real, repeated 5×10 CV, pre-specified rule in the script header)

| Target (features) | n | Best model | Score (mean, SD over folds) | Baseline | Passes |
|---|---|---|---|---|---|
| Systolic event (age, exon, type) | 162 (61 events) | RF | AUC 0.738 (0.073) | 0.5 | yes |
| Systolic event (+CK, aldolase, BNP, HR, BP) | 162 | RF | AUC 0.813 (0.074) | 0.5 | yes |
| Systolic event, **all columns (leakage check)** | 162 | RF | AUC 0.997 (0.005) | 0.5 | **do not use** (EF/FS/LVDs define the event) |
| Dilation event | 162 (9 events) | — | — | — | **infeasible** |
| log(CK) (age, exon, type) | 793 | RF | R² 0.560 (0.102) | −0.009 | yes |
| EF (age, exon, type) | 954 | RF | R² 0.329 (0.071) | −0.007 | yes |
| EF (+CK, BNP, aldolase) | 954 | RF | R² 0.434 (0.067) | −0.007 | yes |
| Under-2 walking age (raw, group folds) | 183 | ridge | R² −0.077 (0.072) | −0.032 | **no** |
| Under-2 language abnormal | 217 (73 events) | RF | AUC 0.646 (0.074) | 0.5 | marginal pass |
| Under-2 calf hypertrophy | 217 (141 events) | logreg | AUC 0.623 (0.083) | 0.5 | marginal pass (RF 0.542 fails) |

Under-2 folds are group-aware (StratifiedGroupKFold / group round-robin). Caveat: the feasibility check looked at the full data with a-priori fixed feature sets (no tuning), which is a mild selection effect; row-level folds cannot exclude repeated patients because no patient ID exists.

## 6. Suitability for joint clinical–genetic generation

- **Dryad_Total (969)**: suitable for joint generation of `exon`/`mutation_type` with clinical variables (paired per record). The genetic block is only two variables.
- **Systolic/Dilation/Drug (162)**: usable as separate small tables (event/treatment as extra columns), not linked to Dryad_Total by identifier.
- **Under-2 (211)**: paired mutation class + clinical variables, but heavy missingness, unverified provenance, no defensible TSTR target → not core.
- **ClinVar / E-GEOD-6011 / TREAT-NMD**: not patient data; no patient-level use.

## 7. Leakage risks

1. No patient ID in the Dryad data → the same patient could appear in train and test folds; cannot be excluded.
2. Isoform flags = f(exon); FS = f(LVDd, LVDs); E/A = f(peak E, peak A) → must not be generated as independent variables.
3. Systolic event is defined by EF/FS/LVDs → never use those as predictors of the event.
4. Missingness handling must be fit on training folds only.
5. Subset sheets overlap Dryad_Total by content; do not use them as extra “independent” test data for models trained on Dryad_Total.
