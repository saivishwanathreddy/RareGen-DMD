"""
metrics.py -- frozen evaluation protocol (fidelity, TSTR utility, privacy, consistency).

Everything returns LONG records: dict(family, name, value[, target, predictor, scheme, reference]).
Real reference frames are RAW (original units, NaN = missing). Synthetic frames are the DECODED raw frames.
Derived columns (D1: fs, e_a_ratio) are recomputed on BOTH sides before comparison.
"""
import os
import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------------- targets (frozen definitions)
def _y_logck(d): return np.log(d["ck"].where(d["ck"] > 0))
def _y_ef(d): return d["ef"].astype(float)
def _y_event(d): return d["event"].astype(float)
def _y_lang(d): return d["language"].map({"abnormal": 1.0, "normal": 0.0})
def _y_calf(d): return d["calf_hypertrophy"].map({"yes": 1.0, "no": 0.0})

G = ["age_years", "exon", "mutation_type"]
TARGETS = {
    "T1_log_ck": dict(dataset="D1", y=_y_logck, features=G, task="reg"),
    "T2a_ef": dict(dataset="D1", y=_y_ef, features=G, task="reg"),
    "T2b_ef_labs": dict(dataset="D1", y=_y_ef, features=G + ["ck", "aldolase", "bnp"], task="reg"),
    "T3a_systolic_event": dict(dataset="D2", y=_y_event, features=G, task="clf"),
    "T3b_systolic_event_labs": dict(dataset="D2", y=_y_event, features=G + ["ck", "aldolase", "bnp", "hr", "sbp", "dbp"], task="clf"),
    "T4a_language_abnormal": dict(dataset="D3", y=_y_lang, features=["age_dx_months", "ck_u_l", "mutation_class"], task="clf"),
    "T4b_calf_hypertrophy": dict(dataset="D3", y=_y_calf, features=["age_dx_months", "ck_u_l", "mutation_class"], task="clf"),
}
FORBIDDEN_FOR_EVENT = {"lvdd", "lvds", "fs", "ef"}
for _t, _s in TARGETS.items():
    if _t.startswith("T3"):
        assert not (set(_s["features"]) & FORBIDDEN_FOR_EVENT)


def targets_for(dataset):
    return [t for t, s in TARGETS.items() if s["dataset"] == dataset]


def _prep(num, cat):
    return ColumnTransformer([("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
                              ("c", OneHotEncoder(handle_unknown="ignore"), cat)])


def _models(task, seed):
    if task == "reg":
        return {"ridge": lambda: Ridge(alpha=1.0), "rf": lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=seed, n_jobs=1)}
    return {"logreg": lambda: LogisticRegression(C=1.0, max_iter=2000), "rf": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=seed, n_jobs=1)}


def _xy(df, tid):
    s = TARGETS[tid]
    y = s["y"](df)
    m = y.notna().values
    X = df.loc[m, s["features"]].copy()
    num = [c for c in s["features"] if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in s["features"] if c not in num]
    for c in cat: X[c] = X[c].astype(object).where(X[c].notna(), "__missing__").astype(str)
    return X.reset_index(drop=True), y[m].values.astype(float), num, cat


def utility(tid, real_train, real_test, synth, seed):
    """TSTR (train synthetic -> test real TEST), TRTR (train real train -> test real TEST), trivial baseline."""
    s = TARGETS[tid]; recs = []
    Xte, yte, num, cat = _xy(real_test, tid)
    sources = {"TSTR": synth, "TRTR": real_train}
    for scheme, tr in sources.items():
        Xtr, ytr, _, _ = _xy(tr, tid)
        for mname, mk in _models(s["task"], seed).items():
            val = {}
            ok = len(ytr) >= 20 and (s["task"] == "reg" or len(np.unique(ytr)) == 2) and len(yte) >= 5 and (s["task"] == "reg" or len(np.unique(yte)) == 2)
            if ok:
                pipe = Pipeline([("p", _prep(num, cat)), ("m", mk())]).fit(Xtr, ytr)
                if s["task"] == "reg":
                    p = pipe.predict(Xte); val = {"r2": r2_score(yte, p), "mae": mean_absolute_error(yte, p), "rmse": float(np.sqrt(mean_squared_error(yte, p)))}
                else:
                    pr = pipe.predict_proba(Xte)[:, 1]; val = {"roc_auc": roc_auc_score(yte, pr), "balanced_accuracy": balanced_accuracy_score(yte, (pr >= 0.5).astype(int))}
            for k in (["r2", "mae", "rmse"] if s["task"] == "reg" else ["roc_auc", "balanced_accuracy"]):
                recs.append(dict(family="utility", target=tid, predictor=mname, scheme=scheme, name=k, value=val.get(k, np.nan)))
    # trivial baseline (mean / prior), trained on the real train fold
    Xtr, ytr, _, _ = _xy(real_train, tid)
    if s["task"] == "reg":
        b = DummyRegressor().fit(Xtr, ytr); p = b.predict(Xte)
        for k, v in (("r2", r2_score(yte, p)), ("mae", mean_absolute_error(yte, p)), ("rmse", float(np.sqrt(mean_squared_error(yte, p))))):
            recs.append(dict(family="utility", target=tid, predictor="trivial", scheme="BASELINE", name=k, value=v))
    else:
        recs.append(dict(family="utility", target=tid, predictor="trivial", scheme="BASELINE", name="roc_auc", value=0.5))
        recs.append(dict(family="utility", target=tid, predictor="trivial", scheme="BASELINE", name="balanced_accuracy", value=0.5))
    recs.append(dict(family="utility", target=tid, predictor="-", scheme="TSTR", name="n_synth_rows_with_target", value=float(len(_xy(synth, tid)[1]))))
    return recs


# ----------------------------------------------------------------------------- fidelity
def fidelity(real, synth, num_cols, cat_cols, tag):
    recs, ks, ws, tv = [], [], [], []
    for c in num_cols:
        a, b = real[c].dropna().values.astype(float), synth[c].dropna().values.astype(float)
        if len(a) < 5 or len(b) < 5:
            continue
        ks.append(sps.ks_2samp(a, b).statistic)
        sd = a.std() if a.std() > 0 else 1.0
        ws.append(sps.wasserstein_distance((a - a.mean()) / sd, (b - a.mean()) / sd))
    for c in cat_cols:
        pa = real[c].astype(object).where(real[c].notna(), "__missing__").astype(str).value_counts(normalize=True)
        pb = synth[c].astype(object).where(synth[c].notna(), "__missing__").astype(str).value_counts(normalize=True)
        idx = pa.index.union(pb.index)
        tv.append(0.5 * float(np.abs(pa.reindex(idx, fill_value=0) - pb.reindex(idx, fill_value=0)).sum()))
    ca, cb = real[num_cols].astype(float).corr(), synth[num_cols].astype(float).corr()
    d = (ca - cb).values; iu = np.triu_indices_from(d, 1); d = d[iu]; d = d[np.isfinite(d)]
    miss = [abs(real[c].isna().mean() - synth[c].isna().mean()) for c in num_cols]
    for name, v in (("ks_mean", np.mean(ks)), ("ks_max", np.max(ks)), ("wasserstein_std_mean", np.mean(ws)),
                    ("categorical_tvd_mean", np.mean(tv) if tv else np.nan), ("corr_rmse", float(np.sqrt(np.mean(d ** 2))) if len(d) else np.nan),
                    ("missing_rate_absdiff_mean", float(np.mean(miss)))):
        recs.append(dict(family=f"fidelity_vs_{tag}", name=name, value=float(v)))
    return recs


# ----------------------------------------------------------------------------- privacy (Gower-style distance, missing-aware)
def gower(A, B, num_cols, cat_cols, ranges):
    n, m = len(A), len(B)
    tot, cnt = np.zeros((n, m)), np.zeros((n, m))
    for c in num_cols:
        a, b = A[c].astype(float).values[:, None], B[c].astype(float).values[None, :]
        d = np.abs(a - b) / ranges[c]; ok = ~np.isnan(d)
        tot += np.where(ok, d, 0.0); cnt += ok
    for c in cat_cols:
        a = np.asarray(A[c].astype(object).where(A[c].notna(), "__missing__").astype(str).to_numpy(dtype=object))[:, None]
        b = np.asarray(B[c].astype(object).where(B[c].notna(), "__missing__").astype(str).to_numpy(dtype=object))[None, :]
        tot += (a != b); cnt += 1
    return tot / np.maximum(cnt, 1)


def privacy(real_train, real_test, synth, num_cols, cat_cols, seed):
    rng = np.random.RandomState(seed); recs = []
    ranges = {c: max(float(real_train[c].max() - real_train[c].min()), 1e-9) for c in num_cols}
    d_st = gower(synth, real_train, num_cols, cat_cols, ranges).min(axis=1)          # synthetic -> nearest train record
    d_tt = gower(real_test, real_train, num_cols, cat_cols, ranges).min(axis=1)      # held-out real -> nearest train record (reference)
    dd = gower(real_train, real_train, num_cols, cat_cols, ranges); np.fill_diagonal(dd, np.inf)
    loo = dd.min(axis=1); near_thr = float(np.percentile(loo, 5))
    for name, v in (("dcr_synth_to_train_median", np.median(d_st)), ("dcr_synth_to_train_p05", np.percentile(d_st, 5)),
                    ("dcr_test_to_train_median", np.median(d_tt)), ("dcr_ratio_synth_over_test", np.median(d_st) / max(np.median(d_tt), 1e-12)),
                    ("exact_copy_rate", float(np.mean(d_st < 1e-6))), ("near_copy_rate", float(np.mean(d_st < near_thr))),
                    ("near_copy_threshold_train_loo_p05", near_thr)):
        recs.append(dict(family="privacy", name=name, value=float(v)))
    # distance-based membership inference against the synthetic release: members = train rows, non-members = test rows (balanced)
    k = min(len(real_test), len(real_train)); mem = real_train.iloc[rng.choice(len(real_train), k, replace=False)]
    non = real_test.iloc[rng.choice(len(real_test), k, replace=False)]
    d_mem = gower(mem, synth, num_cols, cat_cols, ranges).min(axis=1); d_non = gower(non, synth, num_cols, cat_cols, ranges).min(axis=1)
    y = np.r_[np.ones(k), np.zeros(k)]; auc = roc_auc_score(y, -np.r_[d_mem, d_non])
    recs.append(dict(family="privacy", name="mia_auc_distance_attack", value=float(auc)))
    return recs


# ----------------------------------------------------------------------------- consistency
def consistency(dataset, real_train, synth, clip_stats):
    recs = []
    recs.append(dict(family="consistency", name="clipped_fraction_mean", value=clip_stats["clipped_fraction_mean"]))
    if "exon" in synth:
        e = synth["exon"].dropna()
        recs.append(dict(family="consistency", name="exon_valid_integer_in_1_79", value=float(np.mean((e % 1 == 0) & (e >= 1) & (e <= 79)))))
        tcol = "mutation_type"
        seen = set(zip(real_train[tcol], real_train["exon"]))
        pairs = list(zip(synth[tcol], synth["exon"]))
        recs.append(dict(family="consistency", name="unseen_type_exon_pair_rate", value=float(np.mean([p not in seen for p in pairs]))))
        levels = set(real_train[tcol].dropna().unique())
        recs.append(dict(family="consistency", name="mutation_type_valid_level_rate", value=float(synth[tcol].isin(levels).mean())))
    if "mutation_class" in synth:
        levels = set(real_train["mutation_class"].dropna().unique())
        recs.append(dict(family="consistency", name="mutation_class_valid_level_rate", value=float(synth["mutation_class"].isin(levels).mean())))
    if {"sbp", "dbp"} <= set(synth.columns):
        both = synth[["sbp", "dbp"]].dropna()
        recs.append(dict(family="consistency", name="sbp_le_dbp_rate", value=float((both.sbp <= both.dbp).mean()) if len(both) else np.nan))
    return recs


CLINVAR_MAP_NOTE = "descriptive only: ClinVar ascertainment differs from the clinical cohorts; mapping is approximate"


def clinvar_type_tvd(synth, ref_path):
    """Total-variation distance between the synthetic mutation_type mix and ClinVar (single-gene DMD, P/LP) mapped to the 5 Dryad classes."""
    if "mutation_type" not in synth or not os.path.exists(ref_path):
        return []
    r = pd.read_csv(ref_path, dtype=str, keep_default_na=False)
    r = r[r.classification_group.isin(["pathogenic", "likely_pathogenic", "pathogenic_likely_pathogenic"]) & (r.use_for_variant_distribution_checks == "True")]
    def cls(row):
        vt, mc = row["Variant type"], row["Molecular consequence"]
        if vt in ("Deletion", "copy number loss"): return "deletion"
        if vt in ("Duplication", "copy number gain"): return "duplication"
        if vt in ("Insertion", "Indel"): return "small_indel"
        if "nonsense" in mc.split("|"): return "nonsense"
        if {"splice donor variant", "splice acceptor variant"} & set(mc.split("|")): return "splice_site"
        return None
    m = r.apply(cls, axis=1).dropna()
    ref = m.value_counts(normalize=True); syn = synth["mutation_type"].value_counts(normalize=True)
    idx = ref.index.union(syn.index)
    tvd = 0.5 * float(np.abs(ref.reindex(idx, fill_value=0) - syn.reindex(idx, fill_value=0)).sum())
    return [dict(family="reference_clinvar", name="mutation_type_tvd_vs_clinvar_PLP", value=tvd)]


# ----------------------------------------------------------------------------- one call for one (split, model, seed)
def evaluate(dataset, pre, real_train, real_test, synth, clip_stats, seed, clinvar_ref=None):
    add = pre.add_derived
    num_cols = list(pre.num) + (["fs", "e_a_ratio"] if dataset == "D1" else [])
    cat_cols = list(pre.cat)
    rt, rte, sy = add(real_train, dataset), add(real_test, dataset), add(synth, dataset)
    recs = []
    recs += fidelity(rte, sy, num_cols, cat_cols, "test")
    recs += fidelity(rt, sy, num_cols, cat_cols, "train")
    for t in targets_for(dataset):
        recs += utility(t, real_train, real_test, synth, seed)
    recs += privacy(rt, rte, sy, [c for c in pre.num], cat_cols, seed)
    recs += consistency(dataset, real_train, synth, clip_stats)
    if clinvar_ref and dataset in ("D1", "D2"):
        recs += clinvar_type_tvd(synth, clinvar_ref)
    return recs
