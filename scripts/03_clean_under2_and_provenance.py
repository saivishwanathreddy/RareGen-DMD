"""
03_clean_under2_and_provenance.py -- RareGen-DMD v2, step 1b.

(1) Under-2: build a documented cleaned copy of the RAW xlsx.
    * ALL 217 raw rows are kept (v1 silently dropped the 6 rows of the 3 colliding Patient No values).
    * Internal id U2_#### (raw row order) is a SAFE SURROGATE. Raw Patient No is kept only in
      data/restricted/under2_id_map.csv (hospital numbers -> do not publish / do not commit).
    * Birth date / examination date are NOT carried into the modelling table (re-identification risk, not clinical
      features; age at diagnosis in months is given directly).
    * ID collisions are documented and turned into a `patient_group` so that group-aware folds keep colliding rows
      in the same fold. No collision is "resolved" by guessing.
    * No imputation; NaN stays NaN. Codes are decoded with the labels given in the raw column headers.
(2) Provenance: original Dryad file vs. the compiled workbook's Dryad sheets (cell-by-cell).
"""
import json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
CLEAN = os.path.join(ROOT, "data", "cleaned")
RESTR = os.path.join(ROOT, "data", "restricted")
REP = os.path.join(ROOT, "reports")
for d in (CLEAN, RESTR, REP):
    os.makedirs(d, exist_ok=True)

U2_RAW = os.path.join(RAW, "original_sources", "under2", "Duchenne muscular dystrophy under two years of age .xlsx")
YAM = os.path.join(RAW, "original_sources", "dryad_2m614", "Yamamoto+CIRCVG+database.xlsx")
WB = os.path.join(RAW, "RareGen_DMD_Integrated_Research_Dataset.xlsx")

COLS = ["patient_no_raw", "exam_date_raw", "birth_date_raw", "birth_date_dup_col", "age_dx_months", "dx_method_code", "ck_u_l",
        "calf_hypertrophy_code", "carrier_mother_code", "mutation_class_code", "nonsense_frameshift_code",
        "walking_age_months", "language_code", "daily_oral_steroid_code", "steroid_start_age_years"]
MAPS = {"dx_method_code": {1: "ck_elevation", 2: "transaminase_elevation", 3: "clinical_symptoms"},
        "calf_hypertrophy_code": {0: "no", 1: "yes"}, "carrier_mother_code": {0: "no", 1: "yes"},
        "mutation_class_code": {1: "deletion", 2: "duplication", 3: "point_mutation"},
        "nonsense_frameshift_code": {1: "nonsense", 2: "frameshift"},
        "language_code": {1: "normal", 2: "abnormal"}, "daily_oral_steroid_code": {1: "yes"}}


def main():
    aud = json.load(open(os.path.join(REP, "data_audit_numbers.json")))
    raw = pd.read_excel(U2_RAW, sheet_name=0)
    assert raw.shape == (217, 15), raw.shape
    raw.columns = COLS
    pid = raw.patient_no_raw.astype(str).str.strip()
    bd = pd.to_datetime(raw.birth_date_raw, errors="coerce")
    ex = pd.to_datetime(raw.exam_date_raw, errors="coerce")   # one raw value is text ('30-Agu-18'); left unparsed, not used
    # ---- collision analysis (documentation only; no resolution by guessing)
    coll = pid.duplicated(keep=False)
    groups = {}
    for p in sorted(pid[coll].unique()):
        idx = raw.index[pid == p]
        same_birth = bd[idx].nunique() == 1
        same_exam = ex[idx].nunique(dropna=False) == 1
        groups[p] = {"rows": [int(i) for i in idx], "same_birth_date": bool(same_birth), "same_exam_date": bool(same_exam),
                     "differing_columns": [c for c in COLS[4:] if raw.loc[idx, c].astype(str).nunique() > 1],
                     "reading": ("same birth date and exam date; differs only in listed columns -> possible duplicate entry (unresolved)"
                                 if same_birth and same_exam else
                                 "different birth dates -> likely different children sharing a Patient No (unresolved)")}
    df = pd.DataFrame({"internal_id": [f"U2_{i:04d}" for i in range(1, len(raw) + 1)], "source_row": np.arange(2, len(raw) + 2)})
    # patient_group: identical raw Patient No -> same group id (used for group-aware folds)
    df["patient_group"] = pd.factorize(pid)[0]
    df["id_collision_flag"] = coll.values.astype(int)
    df["id_has_suffix_flag"] = (~pid.str.fullmatch(r"\d+")).astype(int).values
    for c in COLS[4:]:
        if c in ("nonsense_frameshift_code",):
            pass
        df[c] = raw[c].values
    for c, m in MAPS.items():
        df[c.replace("_code", "")] = raw[c].map(m).values
    df = df.rename(columns={"dx_method": "dx_method", "mutation_class": "mutation_class"})
    df.to_csv(os.path.join(CLEAN, "under2_records.csv"), index=False)
    pd.DataFrame({"internal_id": df.internal_id, "patient_no_raw": raw.patient_no_raw.astype(str)}).to_csv(
        os.path.join(RESTR, "under2_id_map.csv"), index=False)

    # ---- reconcile with the v1 legacy cleaned file (what v1 removed)
    leg = pd.read_csv(os.path.join(RAW, "legacy_project_files", "Under2_conservative_model_cohort.csv"))
    rc = ["age_dx_months", "dx_method_code", "ck_u_l", "calf_hypertrophy_code", "carrier_mother_code", "mutation_class_code",
          "nonsense_frameshift_code", "walking_age_months", "language_code", "daily_oral_steroid_code", "steroid_start_age_years"]
    lc = ["age_at_diagnosis_months", "diagnosis_method_code", "ck_at_diagnosis_u_l", "calf_hypertrophy_at_diagnosis", "carrier_mother",
          "mutation_class_code", "mutation_consequence_code", "independent_walking_age_months", "language_development_code",
          "daily_oral_steroid", "age_started_steroids_years"]
    key = lambda d, cols: d[cols].astype(object).where(d[cols].notna(), "NA").astype(str).agg("|".join, axis=1).str.replace(r"\.0(?=\||$)", "", regex=True)
    kr, kl = key(df, rc), key(leg, lc)
    removed = df[~kr.isin(set(kl))]
    aud["under2_raw"] = {
        "file": os.path.basename(U2_RAW), "sheet": "Sayfa1", "rows": len(df), "columns_raw": 15,
        "unique_patient_no": int(pid.nunique()), "duplicated_patient_no_values": int(pid.duplicated().sum()),
        "colliding_ids": groups, "id_with_suffix": pid[~pid.str.fullmatch(r"\d+")].tolist(),
        "fully_identical_rows_incl_id": int(raw.duplicated(keep=False).sum()),
        "identical_rows_excluding_id": int(raw.drop(columns="patient_no_raw").duplicated(keep=False).sum()),
        "missingness_pct": (df[["age_dx_months", "dx_method_code", "ck_u_l", "calf_hypertrophy_code", "carrier_mother_code",
                                "mutation_class_code", "nonsense_frameshift_code", "walking_age_months", "language_code",
                                "daily_oral_steroid_code", "steroid_start_age_years"]].isna().mean() * 100).round(1).to_dict(),
        "mutation_class_counts": df.mutation_class.value_counts(dropna=False).to_dict(),
        "consequence_only_for_point_mutation": bool(df.loc[df.nonsense_frameshift_code.notna(), "mutation_class"].eq("point_mutation").all()),
        "age_dx_months_range": [int(df.age_dx_months.min()), int(df.age_dx_months.max())],
        "age_dx_vs_exam_minus_birth_within_1.5_months": round(float((((ex - bd).dt.days / 30.44) - raw.age_dx_months).abs().le(1.5).mean()), 3),
        "v1_legacy_rows": len(leg), "raw_rows_absent_from_v1_legacy": int(len(removed)),
        "v1_removed_source_rows": removed.source_row.tolist(),
        "v1_removed_equals_all_colliding_rows": bool(set(removed.index) == set(df.index[coll])),
        "v1_removed_mutation_class": removed.mutation_class.value_counts().to_dict(),
        "steroid_note": "daily_oral_steroid is 1 or NaN only; NaN is ambiguous (no vs unknown) and is NOT recoded",
    }

    # ---- Dryad provenance: original deposit vs. workbook sheets, cell by cell
    orig = pd.read_excel(YAM, sheet_name=None)
    pairs = {"total": "Dryad_Total", "systolic dysfunction": "Dryad_Systolic", "dilation": "Dryad_Dilation", "drug": "Dryad_Drug"}
    prov = {}
    for a, b in pairs.items():
        o = orig[a]; w = pd.read_excel(WB, sheet_name=b)
        same = o.shape == w.shape
        if same:
            w2 = w.copy(); o2 = o.copy(); o2.columns = w2.columns
            same = bool(((o2 == w2) | (o2.isna() & w2.isna())).all().all())
        prov[a] = {"shape": list(o.shape), "cell_identical_to_workbook_sheet": same}
    aud["dryad_provenance"] = {"original_file": "Yamamoto+CIRCVG+database.xlsx (Dryad doi 10.5061/dryad.2m614, v20181117 per file name)",
                               "sheets": prov, "patient_id_column_in_original": False}
    json.dump(aud, open(os.path.join(REP, "data_audit_numbers.json"), "w"), indent=2, default=str)

    with open(os.path.join(CLEAN, "CLEANING_LOG.md"), "a") as f:
        f.write("\n## Under-2 (RAW `Duchenne muscular dystrophy under two years of age .xlsx`, sheet Sayfa1)\n"
                "- 217 rows x 15 columns; ALL rows kept. v1's 211-row 'conservative' file = raw minus every row of the 3 colliding Patient No values (2 deletion + 4 point-mutation patients removed silently).\n"
                "- Internal id `U2_####` (raw row order). Raw Patient No -> `data/restricted/under2_id_map.csv` only. Birth/exam dates not carried over.\n"
                "- `patient_group` = identical raw Patient No; group-aware folds keep colliding rows together. Collisions are documented, not resolved.\n"
                "- Codes decoded with the labels in the raw headers; NaN preserved; steroid NaN not recoded.\n")
    print(json.dumps({k: aud[k] for k in ("under2_raw", "dryad_provenance")}, indent=1, default=str)[:5000])


if __name__ == "__main__":
    main()
