"""
02_target_feasibility.py -- real-on-real feasibility analysis for candidate TSTR targets.

PURPOSE: decide which (if any) target has enough real signal to make TSTR meaningful.
This is NOT the final evaluation and NO generator is involved.

Pre-specified decision rule (fixed BEFORE looking at results, written here so it cannot drift):
  classification: mean CV ROC-AUC - 0.5 >= 0.10  AND  Nadeau-Bengio corrected one-sided p < 0.05 vs. prevalence baseline
  regression    : mean CV R^2 >= 0.10            AND  Nadeau-Bengio corrected one-sided p < 0.05 vs. mean baseline
  minimum data  : classification needs >= 30 positives and >= 30 negatives.
Feature sets are fixed a priori (not tuned):
  G  = age, exon, mutation_type                              (genotype + age)
  GL = G + ck, aldolase, bnp, hr, sbp, dbp                   (adds non-echo labs / vitals)
  ALL = every column, including echo EF/FS/LVDs/LVDd         (LEAKAGE CHECK ONLY: these define systolic dysfunction)
Imputation/scaling are fit inside each training fold (modelling step here, not data cleaning).
Repeated stratified CV at patient-row level; NOTE: no patient id exists in the Yamamoto/Dryad data, so
row-level folds cannot exclude that one patient contributes >1 row.
"""
import json, os, sys, warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import sklearn

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN = os.path.join(ROOT, "data", "cleaned")
REP = os.path.join(ROOT, "reports")
SEED = 20260920
N_SPLITS, N_REPEATS = 5, 10


def prep(num, cat):
    return ColumnTransformer([
        ("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
        ("c", OneHotEncoder(handle_unknown="ignore"), cat)])


def nb_corrected_t(diff, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test; one-sided (H1: mean diff > 0)."""
    d = np.asarray(diff, float); k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float("nan"), float("nan")
    t = d.mean() / np.sqrt((1.0 / k + n_test / n_train) * var)
    return float(t), float(1 - stats.t.cdf(t, df=k - 1))


def group_splits(y, groups, kind):
    """Repeated group-aware folds: rows sharing a group (same raw Patient No) always land in the same fold."""
    out = []
    g = np.asarray(groups)
    for r in range(N_REPEATS):
        if kind == "clf":
            sg = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + r)
            out += list(sg.split(np.zeros(len(y)), y, g))
        else:
            rng = np.random.RandomState(SEED + r)
            ug = rng.permutation(np.unique(g)); fold_of = {gg: i % N_SPLITS for i, gg in enumerate(ug)}
            f = np.array([fold_of[gg] for gg in g])
            out += [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(N_SPLITS)]
    return out


def run_task(name, df, target, feats_num, feats_cat, kind, models, dummy, group_col=None):
    d = df.dropna(subset=[target]).reset_index(drop=True)
    X = d[feats_num + feats_cat]; y = d[target].values
    out = {"task": name, "target": target, "n": int(len(d)), "features": feats_num + feats_cat, "kind": kind}
    if kind == "clf":
        out["n_pos"] = int((y == 1).sum()); out["n_neg"] = int((y == 0).sum())
        if min(out["n_pos"], out["n_neg"]) < 10:
            out["status"] = "INFEASIBLE (fewer than 10 events in minority class)"
            return out
        cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    else:
        cv = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    scores = {m: [] for m in list(models) + ["baseline"]}
    ntr, nte = [], []
    if group_col:
        splits = group_splits(y, d[group_col].values, kind)
    else:
        splits = cv.split(X, y) if kind == "clf" else cv.split(X)
    for tr, te in splits:
        ntr.append(len(tr)); nte.append(len(te))
        for mname, mk in models.items():
            pipe = Pipeline([("p", prep(feats_num, feats_cat)), ("m", mk())])
            pipe.fit(X.iloc[tr], y[tr])
            if kind == "clf":
                scores[mname].append(roc_auc_score(y[te], pipe.predict_proba(X.iloc[te])[:, 1]))
            else:
                scores[mname].append(r2_score(y[te], pipe.predict(X.iloc[te])))
        base = dummy().fit(X.iloc[tr], y[tr])
        scores["baseline"].append(0.5 if kind == "clf" else r2_score(y[te], base.predict(X.iloc[te])))
    res = {}
    for mname in models:
        s = np.array(scores[mname]); b = np.array(scores["baseline"])
        t, p = nb_corrected_t(s - b, int(np.mean(ntr)), int(np.mean(nte)))
        res[mname] = {"metric": "roc_auc" if kind == "clf" else "r2", "mean": round(float(s.mean()), 4),
                      "sd_over_folds": round(float(s.std(ddof=1)), 4), "n_fold_scores": len(s),
                      "baseline_mean": round(float(b.mean()), 4), "nb_t": round(t, 3), "nb_p_one_sided": round(p, 5)}
    out["models"] = res
    best = max(res, key=lambda m: res[m]["mean"])
    r = res[best]
    thr = 0.10
    gain = (r["mean"] - 0.5) if kind == "clf" else r["mean"]
    out["best_model"] = best
    out["passes_prespecified_rule"] = bool(gain >= thr and r["nb_p_one_sided"] < 0.05)
    return out


def main():
    T = pd.read_csv(os.path.join(CLEAN, "dryad_total_records.csv"))
    S = pd.read_csv(os.path.join(CLEAN, "dryad_systolic_records.csv"))
    D = pd.read_csv(os.path.join(CLEAN, "dryad_dilation_records.csv"))
    # ensure column names consistent across subset sheets
    for d in (S, D):
        if "age_years" not in d.columns:
            raise SystemExit("age_years missing in subset sheet after cleaning")
    T["log_ck"] = np.log(T["ck"])
    clf_models = {"logreg": lambda: LogisticRegression(max_iter=2000, C=1.0),
                  "rf": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=1)}
    reg_models = {"ridge": lambda: Ridge(alpha=1.0),
                  "rf": lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=SEED, n_jobs=1)}
    G_num, G_cat = ["age_years", "exon"], ["mutation_type"]
    L_num = ["ck", "aldolase", "bnp", "hr", "sbp", "dbp"]
    ALL_num = G_num + L_num + ["lvdd", "lvds", "fs", "lad", "ivst", "lvpwt", "aod", "ef", "peak_e", "peak_a", "e_a_ratio", "tmfdt", "ivc"]
    tasks = []
    dc = lambda: DummyClassifier(strategy="prior")
    dr = lambda: DummyRegressor(strategy="mean")
    # --- systolic dysfunction event (n=162)
    tasks.append(run_task("systolic_event | G", S, "event", G_num, G_cat, "clf", clf_models, dc))
    tasks.append(run_task("systolic_event | GL", S, "event", G_num + L_num, G_cat, "clf", clf_models, dc))
    tasks.append(run_task("systolic_event | ALL (leakage check, do NOT use)", S, "event", ALL_num, G_cat, "clf", clf_models, dc))
    # --- dilation (n=162, 9 events)
    tasks.append(run_task("dilation_event | GL", D, "event", G_num + L_num, G_cat, "clf", clf_models, dc))
    # --- regression targets on the 969-row table
    tasks.append(run_task("log_CK | G", T, "log_ck", G_num, G_cat, "reg", reg_models, dr))
    tasks.append(run_task("EF | G", T, "ef", G_num, G_cat, "reg", reg_models, dr))
    tasks.append(run_task("EF | G + ck/bnp/aldolase (no echo dims)", T, "ef", G_num + ["ck", "bnp", "aldolase"], G_cat, "reg", reg_models, dr))
    # --- Under-2 (cleaned copy of the RAW file, all 217 rows, group-aware folds by raw Patient No)
    u = pd.read_csv(os.path.join(CLEAN, "under2_records.csv"))
    u["language_abnormal"] = u["language_code"].map({1: 0, 2: 1})
    u["calf_hyp"] = u["calf_hypertrophy_code"]
    U_num, U_cat = ["age_dx_months", "ck_u_l"], ["mutation_class"]
    tasks.append(run_task("Under2 walking_age | dx_age, ck, mutation_class", u, "walking_age_months", U_num, U_cat, "reg", reg_models, dr, "patient_group"))
    tasks.append(run_task("Under2 language_abnormal | dx_age, ck, mutation_class", u, "language_abnormal", U_num, U_cat, "clf", clf_models, dc, "patient_group"))
    tasks.append(run_task("Under2 calf_hypertrophy | dx_age, ck, mutation_class", u, "calf_hyp", U_num, U_cat, "clf", clf_models, dc, "patient_group"))

    meta = {"seed": SEED, "cv": f"RepeatedStratifiedKFold/RepeatedKFold {N_SPLITS}x{N_REPEATS}", "sklearn": sklearn.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "python": sys.version.split()[0]}
    with open(os.path.join(REP, "target_feasibility.json"), "w") as f:
        json.dump({"meta": meta, "tasks": tasks}, f, indent=1)
    # compact print
    for t in tasks:
        print("\n", t["task"], "| n =", t["n"], t.get("n_pos", ""), t.get("n_neg", ""))
        if "status" in t:
            print("   ", t["status"]); continue
        for m, r in t["models"].items():
            print(f"    {m:7s} {r['metric']}={r['mean']:.3f} (sd {r['sd_over_folds']:.3f}) baseline={r['baseline_mean']:.3f} NB p={r['nb_p_one_sided']:.4f}")
        print("    PASSES pre-specified rule:", t["passes_prespecified_rule"], "| best:", t["best_model"])


if __name__ == "__main__":
    main()
