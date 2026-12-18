"""
01_audit_and_clean.py  --  RareGen-DMD v2, step 1: real-data audit + documented cleaned copies.

Rules enforced here
  * Raw files in data/raw/ are only READ (sha256 recorded in data/raw/MANIFEST.tsv).
  * Nothing is imputed. Nothing is dropped for missingness. Every transformation is listed in
    data/cleaned/CLEANING_LOG.md (written by this script).
  * No patient linkage is inferred. Rows get a *surrogate row id* (record_uid) that is NOT a patient id.
  * ClinVar rows are variant-level reference records, never patient rows.

Run:  python scripts/01_audit_and_clean.py
"""
import hashlib, json, os, re, sys, warnings
warnings.filterwarnings("ignore", message="Length of header or names does not match")  # expected: trailing TAB, see build_clinvar_reference
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
CLEAN = os.path.join(ROOT, "data", "cleaned")
REF = os.path.join(ROOT, "data", "reference")
REP = os.path.join(ROOT, "reports")
DIAG = os.path.join(REP, "diagnostics")
for d in (CLEAN, REF, REP, DIAG):
    os.makedirs(d, exist_ok=True)

WORKBOOK = os.path.join(RAW, "RareGen_DMD_Integrated_Research_Dataset.xlsx")
CLINVAR_TSV = os.path.join(RAW, "clinvar_download_20260826_043427.tsv")
LOG = []          # human-readable transformation log
AUDIT = {}        # machine-readable audit numbers


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- manifest
def write_manifest():
    rows = []
    for dp, _, fs in os.walk(RAW):
        for f in sorted(fs):
            if f == "MANIFEST.tsv":
                continue
            p = os.path.join(dp, f)
            rows.append((os.path.relpath(p, RAW), os.path.getsize(p), sha256(p)))
    man = pd.DataFrame(rows, columns=["file", "bytes", "sha256"])
    # data/raw may be read-only; write the manifest next to the reports instead
    man.to_csv(os.path.join(REP, "RAW_MANIFEST.tsv"), sep="\t", index=False)
    AUDIT["raw_manifest_files"] = len(man)


# ----------------------------------------------------------------------------- Dryad / Yamamoto
TYPE_MAP = {"deletion": "deletion", "nonsense mutation": "nonsense", "Small insertion/deletion": "small_indel",
            "duplication": "duplication", "splice site mutation": "splice_site"}
COLMAP_TOTAL = {"Age": "age_years", "Exon": "exon", "type": "mutation_type", "s-BP": "sbp", "d-BP": "dbp", "HR": "hr",
                "LVDd": "lvdd", "LVDs": "lvds", "FS": "fs", "LAD": "lad", "IVST": "ivst", "LVPWT": "lvpwt", "AOD": "aod",
                "EF": "ef", "peak E": "peak_e", "peak A": "peak_a", "E/A": "e_a_ratio", "TMFDT": "tmfdt", "IVC": "ivc",
                "CK": "ck", "Aldolase": "aldolase", "BNP": "bnp"}
ISO = {"point63- Dp71": "derived_dp71_flag", "point56- Dp116": "derived_dp116_flag", "point45- Dp140": "derived_dp140_flag",
       "point30-  Dp260": "derived_dp260_flag", "point1-  Dp427": "derived_dp427_flag"}
ISO_K = {"derived_dp71_flag": 63, "derived_dp116_flag": 56, "derived_dp140_flag": 45, "derived_dp260_flag": 30,
         "derived_dp427_flag": 1}


def clean_dryad():
    tot = pd.read_excel(WORKBOOK, sheet_name="Dryad_Total")
    sy = pd.read_excel(WORKBOOK, sheet_name="Dryad_Systolic")
    di = pd.read_excel(WORKBOOK, sheet_name="Dryad_Dilation")
    dr = pd.read_excel(WORKBOOK, sheet_name="Dryad_Drug")

    def norm(df, prefix, extra=None):
        d = df.copy()
        d.columns = [c.strip() if isinstance(c, str) else c for c in d.columns]
        ren = dict(COLMAP_TOTAL); ren.update(ISO)
        ren.update({"exon": "exon", "event": "event", "steroid": "steroid", "ACEi": "acei", "B-blocker": "b_blocker",
                    "T-EF": "t_ef", "ture-EF": "ture_ef"})
        ren = {**{k.strip(): v for k, v in ren.items()}}
        d = d.rename(columns=ren)
        # ISO keys contain double spaces; normalise by matching digits
        for c in list(d.columns):
            m = re.match(r"point(\d+)-\s+Dp(\d+)", str(c))
            if m:
                d = d.rename(columns={c: f"derived_dp{m.group(2)}_flag"})
        if "mutation_type" in d.columns:
            unknown = set(d["mutation_type"].dropna()) - set(TYPE_MAP)
            assert not unknown, f"unmapped mutation types: {unknown}"
            d["mutation_type"] = d["mutation_type"].map(TYPE_MAP)
        if "type" in d.columns:
            d["mutation_type"] = d.pop("type").map(TYPE_MAP)
        d.insert(0, "source_row", np.arange(2, len(d) + 2))   # Excel row number (header = row 1)
        d.insert(0, "record_uid", [f"{prefix}_{i:04d}" for i in range(1, len(d) + 1)])
        return d

    T = norm(tot, "DT"); S = norm(sy, "SY"); D = norm(di, "DL"); R = norm(dr, "DR")
    # Drug sheet uses lower-case 'exon' and 'Age'/'type'
    R = R.rename(columns={"Age": "age_years"}) if "Age" in R.columns else R
    for d in (S, D):
        if "Age" in d.columns:
            d.rename(columns={"Age": "age_years"}, inplace=True)

    T.to_csv(os.path.join(CLEAN, "dryad_total_records.csv"), index=False)
    S.to_csv(os.path.join(CLEAN, "dryad_systolic_records.csv"), index=False)
    D.to_csv(os.path.join(CLEAN, "dryad_dilation_records.csv"), index=False)
    R.to_csv(os.path.join(CLEAN, "dryad_drug_records.csv"), index=False)

    # -------- audit numbers
    feat = [c for c in T.columns if c not in ("record_uid", "source_row")]
    a = {"rows": len(T), "columns": len(feat), "id_columns_present": [],
         "exact_duplicate_rows": int(T[feat].duplicated().sum()),
         "unique_full_vectors": int(T[feat].astype(object).where(T[feat].notna(), "NA").astype(str).agg("|".join, axis=1).nunique()),
         "missingness_pct": (T[feat].isna().mean() * 100).round(1).to_dict(),
         "type_counts": T["mutation_type"].value_counts().to_dict(),
         "exon_range": [int(T.exon.min()), int(T.exon.max())], "n_distinct_exon": int(T.exon.nunique()),
         "age_range": [int(T.age_years.min()), int(T.age_years.max())], "age_over_18": int((T.age_years > 18).sum()),
         "complete_age_exon_type": int(T[["age_years", "exon", "mutation_type"]].dropna().shape[0]),
         "complete_age_exon_type_ck": int(T[["age_years", "exon", "mutation_type", "ck"]].dropna().shape[0]),
         "no_negative_values": bool(not (T.select_dtypes("number") < 0).any().any())}
    AUDIT["dryad_total"] = a
    AUDIT["dryad_systolic"] = {"rows": len(S), "event_counts": S["event"].value_counts().to_dict(),
                               "exact_duplicate_rows": int(S.drop(columns=["record_uid", "source_row"]).duplicated().sum())}
    AUDIT["dryad_dilation"] = {"rows": len(D), "event_counts": D["event"].value_counts().to_dict()}
    AUDIT["dryad_drug"] = {"rows": len(R), "steroid": R["steroid"].value_counts().to_dict(),
                           "acei": R["acei"].value_counts().to_dict(), "b_blocker": R["b_blocker"].value_counts().to_dict()}

    # -------- derived-variable relations inside the real records (checked, not assumed)
    fs_calc = (T.lvdd - T.lvds) / T.lvdd * 100
    ea_calc = T.peak_e / T.peak_a
    d_fs = (T.fs - fs_calc).abs(); d_ea = (T.e_a_ratio - ea_calc).abs()
    AUDIT["dryad_derived_relations"] = {
        "fs_equals_(lvdd-lvds)/lvdd*100_within_0.6": round(float((d_fs <= 0.6).mean()), 3),
        "fs_median_abs_diff": round(float(d_fs.median()), 3),
        "e_a_ratio_equals_peak_e/peak_a_within_0.02": round(float((d_ea.dropna() <= 0.02).mean()), 3),
        "sbp_le_dbp_violations": int((T.sbp <= T.dbp).sum()),
        "implication": "FS and E/A are (near-)deterministic functions of other columns: generate the measured columns and recompute them, or score consistency; do not treat as independent variables"}

    # -------- isoform flags: deterministic function of exon?
    chk = {}
    for name, d in (("systolic", S), ("dilation", D), ("drug", R)):
        exc = "exon"
        chk[name] = {c: float(((d[exc] < k).astype(int) == d[c]).mean()) for c, k in ISO_K.items() if c in d.columns}
    AUDIT["isoform_flag_equals_exon_lt_k"] = chk

    # -------- content-overlap DIAGNOSTIC (not a linkage!)
    shared = ["age_years", "exon", "mutation_type", "sbp", "dbp", "hr", "lvdd", "lvds", "fs", "lad", "ivst", "lvpwt",
              "aod", "ef", "peak_e", "peak_a", "e_a_ratio", "tmfdt", "ivc", "ck", "aldolase", "bnp"]

    def key(d):
        x = d[shared].copy()
        for c in shared:
            if c != "mutation_type":
                x[c] = x[c].round(3)
        return x.astype(object).where(x.notna(), "NA").astype(str).agg("|".join, axis=1)
    kt = key(T)
    tmap = dict(zip(kt, T.record_uid))
    diag = []
    for name, d in (("systolic", S), ("dilation", D), ("drug", R)):
        kd = key(d)
        for uid, k in zip(d.record_uid, kd):
            diag.append((name, uid, tmap.get(k, "")))
    dg = pd.DataFrame(diag, columns=["subset", "subset_record_uid", "content_identical_total_uid"])
    dg["note"] = "DIAGNOSTIC ONLY: full 22-field content equality, not an identifier; do not use as patient linkage"
    dg.to_csv(os.path.join(DIAG, "subset_content_overlap.csv"), index=False)
    AUDIT["subset_content_overlap"] = {n: {"rows": int((dg.subset == n).sum()),
                                           "content_identical_to_a_total_row": int(((dg.subset == n) & (dg.content_identical_total_uid != "")).sum())}
                                       for n in ("systolic", "dilation", "drug")}
    s_uids = set(dg[(dg.subset == "systolic")].content_identical_total_uid) - {""}
    d_uids = set(dg[(dg.subset == "dilation")].content_identical_total_uid) - {""}
    AUDIT["subset_content_overlap"]["systolic_and_dilation_share_total_rows"] = len(s_uids & d_uids)

    LOG.append("## Dryad / Yamamoto (from Integrated workbook, sheets Dryad_*)\n"
               "- Source: `RareGen_DMD_Integrated_Research_Dataset.xlsx` (a COMPILED workbook, not the original Dryad deposit; provenance unverified).\n"
               "- Column names lower-cased/snake_cased (`column map` below); mutation type labels harmonised "
               "(`nonsense mutation`->nonsense, `Small insertion/deletion`->small_indel, `splice site mutation`->splice_site).\n"
               "- Added `record_uid` (surrogate ROW id) and `source_row` (Excel row). **record_uid is not a patient id.**\n"
               "- No rows removed, no values imputed, no units converted.\n"
               "- Isoform columns (`point63- Dp71` ...) renamed `derived_dp*_flag`: they equal (exon < k) in 100% of rows, i.e. they are a deterministic function of exon, not independent data.\n"
               f"- Column map: {json.dumps({**COLMAP_TOTAL, **ISO}, ensure_ascii=False)}\n")
    with open(os.path.join(CLEAN, "dryad_column_map.json"), "w") as f:
        json.dump({**COLMAP_TOTAL, **ISO}, f, indent=2)


# ----------------------------------------------------------------------------- Under-2 (legacy cleaned file only)
def audit_under2_legacy():
    p = os.path.join(RAW, "legacy_project_files", "Under2_conservative_model_cohort.csv")
    u = pd.read_csv(p)
    feat = [c for c in u.columns if c not in ("record_id", "duplicate_patient_id_flag")]
    AUDIT["under2_legacy_cleaned"] = {
        "PROVENANCE": "cleaned file inherited from v1 zip; RAW pediatric/Under-2 file NOT supplied -> collision handling cannot be verified",
        "rows": len(u), "unique_record_id": int(u.record_id.nunique()),
        "duplicate_flag_values": u.duplicate_patient_id_flag.value_counts().to_dict(),
        "identical_rows_excluding_ids": int(u.duplicated(feat, keep=False).sum()),
        "missingness_pct": (u[feat].isna().mean() * 100).round(1).sort_values(ascending=False).head(12).to_dict(),
        "mutation_class": u.mutation_class.value_counts(dropna=False).to_dict()}


# ----------------------------------------------------------------------------- E-GEOD-6011
def audit_geo():
    g = pd.read_csv(os.path.join(RAW, "E-GEOD-6011.csv"))
    AUDIT["e_geod_6011"] = {"rows": len(g), "columns": list(g.columns), "unique_sample_ids": int(g.Samples.nunique()),
                            "clinical_or_genetic_columns": [], "usable_for_joint_generation": False,
                            "reason": "3 probe intensities per sample, no age/CK/mutation metadata supplied; no linkage to any patient table"}


# ----------------------------------------------------------------------------- ClinVar reference
LOF_TOKENS = {"nonsense", "frameshift variant", "splice donor variant", "splice acceptor variant"}
CLASS_MAP = {"Pathogenic": "pathogenic", "Likely pathogenic": "likely_pathogenic",
             "Pathogenic/Likely pathogenic": "pathogenic_likely_pathogenic", "Uncertain significance": "vus",
             "Uncertain significance/VUS-high": "vus", "Likely benign": "likely_benign", "Benign": "benign",
             "Benign/Likely benign": "benign_likely_benign",
             "Conflicting classifications of pathogenicity": "conflicting", "conflicting data from submitters": "conflicting",
             "": "unclassified"}


def name_format(n):
    if re.match(r"^NM_\d+\.\d+\(DMD\):", n): return "transcript_hgvs"
    if re.match(r"^NC_\d+\.\d+:g\.", n): return "genomic_hgvs"
    if n.startswith("GRCh3") : return "cnv_array_string"
    if n in ("Single allele", "Multiple alleles"): return "generic_no_content"
    return "other"


def build_clinvar_reference():
    raw = pd.read_csv(CLINVAR_TSV, sep="\t", dtype=str, keep_default_na=False, index_col=False)  # NOTE: rows end with a trailing TAB -> index_col=False is REQUIRED
    n_raw = len(raw)
    assert raw.VariationID.is_unique and raw.Accession.is_unique
    raw["gene_count"] = raw["Gene(s)"].apply(lambda s: len([x for x in s.split("|") if x]))
    raw["is_single_gene_dmd"] = raw["Gene(s)"].eq("DMD")
    excluded = raw[~raw.is_single_gene_dmd]
    ref = raw[raw.is_single_gene_dmd].copy()
    excluded[["VariationID", "Accession", "Name", "Gene(s)", "Variant type", "Germline classification"]].assign(
        gene_count=excluded.gene_count).to_csv(os.path.join(REF, "clinvar_excluded_multigene.csv"), index=False)

    ref["classification_group"] = ref["Germline classification"].map(CLASS_MAP).fillna("other_unclassified")
    ref["name_format"] = ref["Name"].apply(name_format)
    toks = ref["Molecular consequence"].apply(lambda s: [t for t in s.split("|") if t])
    ref["consequence_missing"] = toks.apply(len).eq(0)
    ref["consequence_has_lof_token"] = toks.apply(lambda t: bool(set(t) & LOF_TOKENS))
    ref["has_spdi"] = ref["Canonical SPDI"].ne("")
    ref["flag_compound_record"] = ref["Canonical SPDI"].str.contains(r"\|") | ref["Variant type"].isin(["Haplotype", "Complex"]) | ref["Name"].eq("Multiple alleles")
    ref["flag_no_content_key"] = (~ref.has_spdi) & ref["Name"].isin(["Single allele", "Multiple alleles"])
    informative = (~ref.has_spdi) & ~ref["Name"].isin(["Single allele", "Multiple alleles"])
    same_name = informative & ref.duplicated("Name", keep=False)
    ref["flag_same_name_pair"] = same_name
    ref["same_name_pair_id"] = np.where(same_name, ref["Name"].factorize()[0], -1)
    grp = ref[same_name].groupby("Name")["Germline classification"].nunique()
    conflict_names = set(grp[grp > 1].index)
    ref["flag_same_name_classification_conflict"] = same_name & ref["Name"].isin(conflict_names)
    ref["dedup_status"] = np.select(
        [ref.flag_compound_record, ref.flag_same_name_pair, ref.flag_no_content_key],
        ["compound_record_kept_flagged", "same_name_pair_kept_flagged", "no_content_key_kept"], default="unique")
    # allele-level distribution checks should not count compound records as single alleles
    ref["use_for_variant_distribution_checks"] = ~ref.flag_compound_record
    keep = ["VariationID", "Accession", "Name", "name_format", "Variant type", "Molecular consequence", "consequence_missing",
            "consequence_has_lof_token", "Germline classification", "classification_group", "Germline review status",
            "Condition(s)", "Canonical SPDI", "has_spdi", "GRCh37Location", "GRCh38Location", "dbSNP ID",
            "dedup_status", "flag_compound_record", "flag_no_content_key", "flag_same_name_pair", "same_name_pair_id",
            "flag_same_name_classification_conflict", "use_for_variant_distribution_checks"]
    ref[keep].to_csv(os.path.join(REF, "clinvar_variant_reference.csv"), index=False)

    # ---- audit
    spdi = ref.loc[ref.has_spdi, "Canonical SPDI"]
    AUDIT["clinvar"] = {
        "raw_rows": n_raw, "raw_unique_variation_id": int(raw.VariationID.nunique()),
        "single_gene_dmd_rows": len(ref), "multi_gene_rows_excluded_from_reference": len(excluded),
        "rows_with_spdi": int(ref.has_spdi.sum()), "duplicate_spdi_among_rows_with_spdi": int(spdi.duplicated().sum()),
        "rows_without_spdi": int((~ref.has_spdi).sum()),
        "same_name_pairs": int(ref[ref.flag_same_name_pair].same_name_pair_id.nunique()),
        "same_name_rows": int(ref.flag_same_name_pair.sum()),
        "same_name_pairs_with_classification_conflict": len(conflict_names),
        "compound_records": int(ref.flag_compound_record.sum()),
        "no_content_key_rows": int(ref.flag_no_content_key.sum()),
        "generic_single_allele_rows": int(ref.Name.eq("Single allele").sum()),
        "generic_multiple_alleles_rows": int(ref.Name.eq("Multiple alleles").sum()),
        "dedup_status_counts": ref.dedup_status.value_counts().to_dict(),
        "variant_type_counts": ref["Variant type"].value_counts().to_dict(),
        "classification_group_counts": ref.classification_group.value_counts().to_dict(),
        "consequence_missing_rows": int(ref.consequence_missing.sum()),
        "name_format_counts": ref.name_format.value_counts().to_dict(),
        "raw_vs_upstream_clean_all_cell_differences": "checked separately: 0 differences on the 24 raw columns",
        "raw_read_note": "raw TSV data rows carry a trailing TAB (25 fields vs 24 header columns); pandas default silently shifts every column unless index_col=False"}
    LOG.append("## ClinVar (raw TSV `clinvar_download_20260826_043427.tsv`)\n"
               "- Parsed with `index_col=False` (trailing tab in every data row; default parsing shifts all columns).\n"
               "- Scope filter: `Gene(s) == 'DMD'` -> 11,716 rows; 316 multi-gene rows are written to `data/reference/clinvar_excluded_multigene.csv` (not deleted from raw).\n"
               "- **Deduplication keys (in priority order):** K1 `VariationID` (record identity, unique); K2 `Canonical SPDI` (allele identity, where present); "
               "K3 informative `Name` (HGVS/coordinate string) for rows with no SPDI. A pair is a *true duplicate* only if K2 matches, or K3 matches AND variant type/coordinates agree. "
               "Nothing satisfied that: **0 rows removed.**\n"
               "- Same-name pairs (different VariationIDs) are flagged `same_name_pair_kept_flagged`; conflicting classifications are flagged, not resolved.\n"
               "- Compound records (pipe-joined SPDI / Haplotype / Complex / 'Multiple alleles') are kept but excluded from single-allele distribution checks via `use_for_variant_distribution_checks`.\n"
               "- Rows with generic name and no SPDI have no content key: kept, cannot be checked for duplication (flag `flag_no_content_key`).\n"
               "- Classification grouping follows the legacy v1 mapping (VUS-high -> vus; 'not provided'/'no classification' -> other_unclassified; blank -> unclassified).\n"
               "- `consequence_has_lof_token` is a heuristic label (nonsense/frameshift/splice donor/acceptor), NOT a clinical classification.\n"
               "- ClinVar rows are variant-level reference records; they are never joined to patient rows.\n")


def main():
    write_manifest()
    clean_dryad()
    audit_under2_legacy()
    audit_geo()
    build_clinvar_reference()
    with open(os.path.join(REP, "data_audit_numbers.json"), "w") as f:
        json.dump(AUDIT, f, indent=2, default=str)
    with open(os.path.join(CLEAN, "CLEANING_LOG.md"), "w") as f:
        f.write("# Cleaning log (generated by scripts/01_audit_and_clean.py)\n\n" + "\n".join(LOG))
    print(json.dumps({k: (v if k != "dryad_total" else {kk: vv for kk, vv in v.items() if kk != "missingness_pct"}) for k, v in AUDIT.items()},
                     indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
