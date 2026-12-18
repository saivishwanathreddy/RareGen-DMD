"""
14_dashboard.py -- RareGen-DMD project dashboard.

Run from the project root (RareGen-DMD_v2/), with the venv active:

    streamlit run scripts/14_dashboard.py

It reads ONLY from files already on disk (evaluation/*.csv, protocol/, splits/,
outputs/synthetic/*.csv) -- it does not recompute or re-run anything, and it does
not hide open items: the "Project Status" tab lists what is verified, what is
pending, and what must never be claimed, sourced from reports/PROJECT_STATE_AUDIT.md
when present.
"""
import glob
import json
import os

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = os.path.join(ROOT, "evaluation")

st.set_page_config(page_title="RareGen-DMD Dashboard", layout="wide")

LOWER_BETTER = {"ks_mean", "ks_max", "wasserstein_std_mean", "categorical_tvd_mean",
                "corr_rmse", "missing_rate_absdiff_mean", "mae", "rmse"}
DATASET_INFO = {
    "D1": ("Primary", "Yamamoto/Dryad total records", 969, 15, "log(CK) primary, EF secondary, systolic event exploratory"),
    "D2": ("Exploratory", "Yamamoto/Dryad systolic dysfunction subset", 162, 25, "systolic event (T3a/T3b)"),
    "D3": ("Supplementary", "Under-2 (all 217 raw records, group-aware folds)", 217, 25, "language abnormal / calf hypertrophy (marginal); walking age excluded"),
}

MODEL_INFO = {
    "S1_autoencoder": ("Ablation stage 1 -- Baseline Autoencoder",
        "A plain deterministic autoencoder over the clinical+genetic features. "
        "No fusion-specific architecture, no diffusion. Serves as the simplest "
        "possible generative baseline for the ablation."),
    "S2_vae": ("Ablation stage 2 -- Variational Autoencoder",
        "Adds a probabilistic latent space (VAE) on top of S1, so sampling from "
        "the prior can generate new synthetic records. On its own (without fusion "
        "conditioning) this stage shows a confirmed generative collapse on D1/D2."),
    "S3_clinical_genetic_fusion": ("Ablation stage 3 -- Multimodal Fusion Baseline",
        "Introduces modality-specific encoders for clinical vs. genetic features, "
        "fused into a shared representation, still without a diffusion generator."),
    "S4_latent_diffusion": ("Ablation stage 4 -- Latent Diffusion (DDPM)",
        "A denoising diffusion probabilistic model trained on the VAE's latent "
        "space (S2), without the fusion representation. Also shows collapse / "
        "near-chance utility on its own -- diffusion alone is not sufficient."),
    "S5_fusion_latent_diffusion": ("Ablation stage 5 -- RareGen-DMD (full model)",
        "The full proposed architecture: latent diffusion conditioned on the "
        "fused clinical+genetic representation from S3. Best fidelity and best "
        "utility across all three datasets in the ablation (see Paired contrasts)."),
    "GaussianCopula": ("Baseline -- Gaussian Copula (SDV)",
        "A classical statistical tabular synthesizer that models marginals and a "
        "Gaussian dependence structure. Fast, no training instability, strong "
        "marginal fidelity, weaker downstream utility than S5."),
    "CTGAN": ("Baseline -- Conditional Tabular GAN",
        "A GAN-based tabular synthesizer (SDV implementation) designed for mixed "
        "categorical/continuous tabular data. Weakest performer on both fidelity "
        "and utility across all three datasets in this project."),
    "TVAE": ("Baseline -- Tabular VAE",
        "A VAE-based tabular synthesizer (SDV implementation), a general-purpose "
        "counterpart to S2 but tuned for tabular data specifically. Competitive on "
        "marginal fidelity, behind S5 on downstream utility."),
}
MODEL_ORDER = list(MODEL_INFO.keys())


@st.cache_data
def load_csv(name):
    p = os.path.join(EV, name)
    return pd.read_csv(p, keep_default_na=False) if os.path.exists(p) else None


@st.cache_data
def load_manifests():
    out = []
    for p in sorted(glob.glob(os.path.join(EV, "run_manifest_*.json"))):
        try:
            out.append(json.load(open(p)))
        except Exception:
            pass
    return out


def coerce(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


status = load_csv("run_status.csv")
summary = load_csv("summary_by_model.csv")
contrasts = load_csv("paired_contrasts.csv")
manifests = load_manifests()

if summary is not None:
    summary = coerce(summary, ["mean", "sd", "n_splits", "ci95_low", "ci95_high"])
if contrasts is not None:
    contrasts = coerce(contrasts, ["n_paired_splits", "mean_diff_b_minus_a", "nb_t", "p", "p_holm", "cohen_dz", "cliffs_delta", "ci95_low", "ci95_high"])
    contrasts["supported_b_better"] = contrasts.get("supported_b_better", "").astype(str)

st.title("RareGen-DMD -- Synthetic Genotype-Phenotype Record Generation")
st.caption("Dashboard reads evaluation/*.csv and outputs/synthetic/*.csv as-is. It does not re-run experiments.")

tabs = st.tabs(["Project status", "Models used", "Run completeness", "Dataset explorer",
                 "Generated data", "Paired contrasts", "Privacy deep-dive", "Data lineage"])

# ------------------------------------------------------------------ Project status
with tabs[0]:
    st.header("Project status")
    if manifests:
        m = manifests[-1]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Protocol version", m.get("protocol_version", "?"))
        c2.metric("Device (last run)", m.get("device", "?"))
        c3.metric("Datasets in last run", ",".join(m.get("args", {}).get("datasets", [])))
        c4.metric("Smoke run?", str(m.get("smoke", "?")))
        with st.expander("Environment recorded in the last run manifest"):
            st.json(m.get("env", {}))
    else:
        st.info("No run_manifest_*.json found in evaluation/ yet.")

    st.subheader("What is verified vs. open")
    st.markdown("""
| Item | Status |
|---|---|
| Frozen protocol, splits, leakage guards | Verified |
| D1 (primary) run, verify, analyze | Done |
| D2 (exploratory) run, verify | Done -- S2/S4 collapse (milder than D1) |
| D3 (supplementary) run, verify | Done -- exact-copy anomaly investigated and explained |
| TabDDPM | Excluded (synthcity not installed) |
| v1.1 sensitivity fix | Decided: not pursued -- v1.0 frozen results stand |
| Final compiled tables / figures | Done -- see reports/RareGen-DMD_Final_Results_Report.md |
| Results & Discussion | Done -- see same report, section 5 |
| Paper (Intro/Related Work/Conclusion) | Not yet written |
| PPT | Not yet built |
""")
    final_path = os.path.join(ROOT, "reports", "FINAL_REPORT.md")
    if os.path.exists(final_path):
        with st.expander("Full FINAL_REPORT.md"):
            st.markdown(open(final_path, encoding="utf-8").read())
    audit_path = os.path.join(ROOT, "reports", "PROJECT_STATE_AUDIT.md")
    if os.path.exists(audit_path):
        with st.expander("Full PROJECT_STATE_AUDIT.md (earlier code/data audit)"):
            st.markdown(open(audit_path, encoding="utf-8").read())
    st.caption(
        "Reminder for viva/paper wording: don't claim real MRI training data, a large paired "
        "real clinical+genetic+imaging cohort, that any generator is privacy-preserving, or "
        "that any model beats another without checking the Paired contrasts tab.")

# ------------------------------------------------------------------ Models used
with tabs[1]:
    st.header("Models used in this project")
    st.caption("Five-stage ablation (S1->S5) plus three general-purpose tabular-synthesis baselines.")
    st.subheader("Ablation stages")
    for key in ["S1_autoencoder", "S2_vae", "S3_clinical_genetic_fusion", "S4_latent_diffusion", "S5_fusion_latent_diffusion"]:
        title, desc = MODEL_INFO[key]
        st.markdown(f"**{title}**  \n{desc}")
        st.markdown("---")
    st.subheader("Baseline tabular synthesizers")
    for key in ["GaussianCopula", "CTGAN", "TVAE"]:
        title, desc = MODEL_INFO[key]
        st.markdown(f"**{title}**  \n{desc}")
        st.markdown("---")
    st.subheader("Considered but excluded")
    st.markdown(
        "**TabDDPM** -- a diffusion-based tabular synthesizer. Excluded from every result in this "
        "project because its dependency (`synthcity`) was never installed. Report as excluded, not "
        "as a losing baseline.")

# ------------------------------------------------------------------ Run completeness
with tabs[2]:
    st.header("Run completeness (from run_status.csv)")
    if status is None:
        st.warning("evaluation/run_status.csv not found.")
    else:
        status["ts"] = pd.to_datetime(status.get("timestamp"), errors="coerce")
        last = status.sort_values("ts").groupby(["dataset", "split", "model", "gen_seed"]).tail(1)
        piv = last.groupby(["dataset", "status"]).size().unstack(fill_value=0)
        st.dataframe(piv, use_container_width=True)
        st.caption("De-duplicated to the LAST status per (dataset, split, model, seed).")
        by_model = last.groupby(["dataset", "model", "status"]).size().unstack(fill_value=0)
        st.dataframe(by_model, use_container_width=True)
        bad = last[last.status == "failed"]
        if len(bad):
            st.warning(f"{len(bad)} runs are marked FAILED (not just not_run):")
            st.dataframe(bad[["dataset", "split", "model", "gen_seed", "error"]], use_container_width=True)
        else:
            st.success("No runs marked FAILED.")

# ------------------------------------------------------------------ Dataset explorer
with tabs[3]:
    st.header("Dataset explorer -- all metrics, all models")
    if summary is None:
        st.warning("evaluation/summary_by_model.csv not found.")
    else:
        ds = st.selectbox("Dataset", sorted(summary.dataset.unique()), format_func=lambda d: f"{d} ({DATASET_INFO.get(d, ('?','?','?','?','?'))[0]})")
        role, desc, n, nsplits, targets = DATASET_INFO.get(ds, ("?", "?", "?", "?", "?"))
        st.info(f"**{role}** -- {desc}. n={n}, {nsplits} frozen splits. Targets: {targets}.")
        fam = st.selectbox("Metric family", sorted(summary[summary.dataset == ds].family.unique()))
        d = summary[(summary.dataset == ds) & (summary.family == fam)].copy()
        if fam == "utility":
            schemes = sorted(d.scheme.unique())
            scheme = st.radio("Scheme", schemes, horizontal=True, index=schemes.index("TSTR") if "TSTR" in schemes else 0)
            d = d[d.scheme == scheme]
            targets_avail = sorted(d.target.unique())
            tgt = st.selectbox("Target", targets_avail)
            d = d[d.target == tgt]
            if "predictor" in d.columns and d.predictor.nunique() > 1:
                pred = st.radio("Predictor", sorted(d.predictor.unique()), horizontal=True)
                d = d[d.predictor == pred]
        metrics = sorted(d.name.unique())
        metric = st.selectbox("Metric", metrics)
        dm = d[d.name == metric].sort_values("mean", ascending=metric in LOWER_BETTER)
        c1, c2 = st.columns([2, 1])
        with c1:
            st.bar_chart(dm.set_index("model")["mean"])
        with c2:
            st.caption("Lower is better" if metric in LOWER_BETTER else "Higher is better")
        st.dataframe(dm[["model", "mean", "sd", "n_splits", "ci95_low", "ci95_high"]].reset_index(drop=True), use_container_width=True)

# ------------------------------------------------------------------ Generated data
with tabs[4]:
    st.header("Generated data -- browse the actual synthetic records")
    if status is None:
        st.warning("evaluation/run_status.csv not found -- cannot locate synthetic_csv paths.")
    else:
        ok_runs = status[(status.status == "ok") & status.synthetic_csv.notna() & (status.synthetic_csv != "")]
        if ok_runs.empty:
            st.warning("No completed runs with a synthetic_csv path found.")
        else:
            ds = st.selectbox("Dataset  ", sorted(ok_runs.dataset.unique()), key="gd_ds")
            sub = ok_runs[ok_runs.dataset == ds]
            model = st.selectbox("Model", [m for m in MODEL_ORDER if m in sub.model.unique()], key="gd_model")
            sub = sub[sub.model == model]
            split = st.selectbox("Split", sorted(sub.split.unique()), key="gd_split")
            sub = sub[sub.split == split]
            seed = st.selectbox("Generation seed", sorted(sub.gen_seed.unique()), key="gd_seed")
            row = sub[sub.gen_seed == seed].iloc[0]
            rel_path = str(row.synthetic_csv).replace("\\", os.sep).replace("/", os.sep)
            full_path = os.path.join(ROOT, rel_path)
            st.caption(f"File: {rel_path}")
            if os.path.exists(full_path):
                synth_df = pd.read_csv(full_path)
                st.write(f"{len(synth_df)} synthetic records, {len(synth_df.columns)} columns")
                n_show = st.slider("Rows to preview", 5, min(200, len(synth_df)), min(50, len(synth_df)))
                st.dataframe(synth_df.head(n_show), use_container_width=True)
                st.download_button("Download this synthetic CSV", synth_df.to_csv(index=False),
                                    file_name=os.path.basename(full_path), mime="text/csv")
                with st.expander("Column-wise summary stats"):
                    st.dataframe(synth_df.describe(include="all").transpose(), use_container_width=True)
            else:
                st.error(f"File not found on disk at expected path: {full_path}")

# ------------------------------------------------------------------ Paired contrasts
with tabs[5]:
    st.header("Paired contrasts -- what is actually statistically supported")
    if contrasts is None:
        st.warning("evaluation/paired_contrasts.csv not found.")
    else:
        ds = st.selectbox("Dataset ", sorted(contrasts.dataset.unique()), key="ds2")
        only_sig = st.checkbox("Only Holm-significant AND supported_b_better = True", value=True)
        d = contrasts[contrasts.dataset == ds].copy()
        if only_sig:
            d = d[(d.p_holm < 0.05) & (d.supported_b_better.str.lower() == "true")]
        st.caption(f"{len(d)} rows shown. supported_b_better=True means Holm-corrected p<0.05 AND bootstrap CI excludes zero AND |Cohen's dz| >= 0.5.")
        st.dataframe(d.sort_values(["family", "name"]).reset_index(drop=True), use_container_width=True)

# ------------------------------------------------------------------ Privacy deep-dive
with tabs[6]:
    st.header("Privacy deep-dive")
    if summary is None:
        st.warning("evaluation/summary_by_model.csv not found.")
    else:
        ds = st.selectbox("Dataset   ", sorted(summary.dataset.unique()), key="ds3")
        priv = summary[(summary.dataset == ds) & (summary.family == "privacy")]
        if ds == "D3":
            st.caption(
                "D3 (Under-2) has a near-zero near-copy threshold from a low-cardinality feature "
                "space (129 distinct combos / 217 patients) -- not confirmed memorization. Use D1 "
                "for privacy claims.")
        wide = priv.pivot_table(index="model", columns="name", values="mean")
        st.dataframe(wide, use_container_width=True)
        if "exact_copy_rate" in wide.columns:
            st.bar_chart(wide["exact_copy_rate"])
        if "mia_auc_distance_attack" in wide.columns:
            st.bar_chart(wide["mia_auc_distance_attack"])

# ------------------------------------------------------------------ Data lineage
with tabs[7]:
    st.header("Data lineage")
    st.markdown("""
| Dataset | Source | Raw rows | Cleaned rows | Real or dummy | Used for |
|---|---|---|---|---|---|
| D1 | Yamamoto/Dryad `total` sheet (Dryad deposit) | 969 | 969 | Real | Primary generator training + evaluation |
| D2 | Yamamoto/Dryad `systolic dysfunction` sheet | 162 | 162 | Real | Exploratory generator training + evaluation |
| D3 | Under-2 raw xlsx (Sayfa1) | 217 | 217 (all kept) | Real | Supplementary generator training + evaluation |
| ClinVar | Raw TSV, `Gene(s)=='DMD'` filter | 12,032 | 11,716 single-gene | Real, variant-level only | Reference/consistency check only |
| E-GEOD-6011 | Raw CSV | 37 samples | -- | Real, no metadata | Not used |
| TREAT-NMD dictionary | xlsx | -- | -- | Schema only | Reference only |
| v1 dummy patients + 32x32 images | Simulated (legacy) | -- | -- | Simulated -- never MRI, never presented as real | Legacy smoke-test only |
""")
    st.caption("ClinVar, Yamamoto/Dryad, Under-2 and E-GEOD-6011 are separate real cohorts, never merged into one patient-level table.")