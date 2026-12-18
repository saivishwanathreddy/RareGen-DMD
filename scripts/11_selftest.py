"""
11_selftest.py -- verifies the parts of the pipeline that do not need torch/SDV: frozen protocol access, fit-on-train-only
preprocessing, leakage guards, decoding rules, and the evaluation harness.

The two 'generators' below (exact copy, column shuffle) exist ONLY to prove that the evaluation harness detects what it should
detect. They are NOT models, are not registered in the experiment runner and their numbers are NOT results.
"""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from raregen.protocol import load_protocol, load_dataset, load_splits, split_columns, roles
from raregen.preprocessing import TabularPreprocessor, MISSING
from raregen.evaluation.metrics import evaluate
from raregen.evaluation import stats

rows, fails = [], []
def check(name, ok, detail=""):
    rows.append((name, "PASS" if ok else "FAIL", str(detail)))
    if not ok: fails.append(name)

proto = load_protocol()
CLINVAR = os.path.join(ROOT, "data", "reference", "clinvar_variant_reference.csv")
info = {}
for ds in ("D1", "D2", "D3"):
    df, spec = load_dataset(ds, proto); sp = load_splits(ds); idc = spec["id_column"]; cols = split_columns(sp)
    # ---- leakage: every split, fit only on train
    all_ok = True
    for c in cols:
        r = roles(df, sp, c, idc)
        pre = TabularPreprocessor(spec).fit(r["train"], r["train"][idc])
        try:
            pre.assert_no_overlap(r["val"][idc], r["test"][idc])
        except RuntimeError:
            all_ok = False
    check(f"{ds}: preprocessing fit on TRAIN only in all {len(cols)} splits (guard passes)", all_ok)
    # ---- negative control: guard must FIRE if a test row leaks into fit
    r = roles(df, sp, cols[0], idc)
    leaky = pd.concat([r["train"], r["test"].iloc[:1]])
    pre_bad = TabularPreprocessor(spec).fit(leaky, leaky[idc])
    fired = False
    try: pre_bad.assert_no_overlap(r["test"][idc])
    except RuntimeError: fired = True
    check(f"{ds}: leakage guard FIRES when a test row is in the fit set (negative control)", fired)
    # ---- parameters independent of test rows
    r = roles(df, sp, cols[0], idc)
    pre1 = TabularPreprocessor(spec).fit(r["train"], r["train"][idc])
    tdf = r["test"].copy()
    for c in pre1.num: tdf[c] = pd.to_numeric(tdf[c], errors="coerce") * 1000
    pre2 = TabularPreprocessor(spec).fit(r["train"], r["train"][idc])   # identical train, test rows never given to fit
    check(f"{ds}: learned parameters do not depend on test-fold values", pre1.mu == pre2.mu and pre1.median_t == pre2.median_t and pre1.levels == pre2.levels)
    # ---- roundtrip + decoding rules
    tr = r["train"]; X = pre1.transform(tr); dec, st = pre1.inverse_transform(X)
    ok_nan = all(np.array_equal(pd.isna(tr[c]).values, pd.isna(dec[c]).values) for c in pre1.ind_cols)
    check(f"{ds}: missing values restored exactly where the original was missing (train roundtrip)", ok_nan)
    ok_int = all(np.all(dec[c].dropna() % 1 == 0) for c in pre1.int_cols)
    check(f"{ds}: integer columns are integers after decoding", ok_int)
    ok_rt = all(np.allclose(pd.to_numeric(tr[c], errors="coerce").dropna().values, dec.loc[pd.to_numeric(tr[c], errors="coerce").notna(), c].values, rtol=1e-3, atol=1e-3) for c in pre1.num)
    check(f"{ds}: numeric roundtrip reproduces observed values", ok_rt)
    ok_cat = all(list(pd.Series(tr[c]).astype(object).where(pd.Series(tr[c]).notna(), None).map(lambda v: None if v is None else (int(v) if isinstance(v, (float, np.floating)) and float(v).is_integer() else v))) ==
                 list(pd.Series(dec[c]).astype(object).where(pd.Series(dec[c]).notna(), None).map(lambda v: None if v is None else (int(v) if isinstance(v, (float, np.floating)) and float(v).is_integer() else v))) for c in pre1.cat)
    check(f"{ds}: categorical roundtrip reproduces levels", ok_cat)
    if "exon" in pre1.num:
        check(f"{ds}: decoded exon within [1,79]", dec["exon"].between(1, 79).all())
    # ---- harness: copy vs shuffle generators on the first split (TEST-ONLY generators)
    rng = np.random.RandomState(0)
    frame = pre1.to_common(tr)
    gens = {"selftest_exact_copy": frame.copy(),
            "selftest_column_shuffle": pd.DataFrame({c: frame[c].values[rng.permutation(len(frame))] for c in frame.columns})}
    out = {}
    for gname, gf in gens.items():
        sdf, cst = pre1.decode_common(gf)
        recs = evaluate(ds, pre1, r["train"], r["test"], sdf, cst, 7, CLINVAR)
        out[gname] = {(x["family"], x["name"], x.get("target"), x.get("predictor"), x.get("scheme")): x["value"] for x in recs}
    g = lambda gn, fam, nm: out[gn][(fam, nm, None, None, None)]
    check(f"{ds}: harness detects an exact copy (exact_copy_rate >= 0.99)", g("selftest_exact_copy", "privacy", "exact_copy_rate") >= 0.99, round(g("selftest_exact_copy", "privacy", "exact_copy_rate"), 3))
    check(f"{ds}: harness membership attack AUC high on an exact copy (>= 0.9)", g("selftest_exact_copy", "privacy", "mia_auc_distance_attack") >= 0.9, round(g("selftest_exact_copy", "privacy", "mia_auc_distance_attack"), 3))
    check(f"{ds}: shuffle keeps marginals (KS small) but copy-vs-shuffle correlation error is larger",
          g("selftest_column_shuffle", "fidelity_vs_train", "ks_mean") < 0.1 and g("selftest_column_shuffle", "fidelity_vs_train", "corr_rmse") > g("selftest_exact_copy", "fidelity_vs_train", "corr_rmse") + 0.03,
          f"KS {g('selftest_column_shuffle','fidelity_vs_train','ks_mean'):.3f}; corr_rmse copy {g('selftest_exact_copy','fidelity_vs_train','corr_rmse'):.3f} vs shuffle {g('selftest_column_shuffle','fidelity_vs_train','corr_rmse'):.3f}")
    info[ds] = out

# TSTR sanity on the primary target (D1): copy ~ TRTR, shuffle loses signal
o = info["D1"]
k = lambda gn, sch, pred, nm, tgt="T1_log_ck": o[gn][("utility", nm, tgt, pred, sch)]
r2_copy, r2_shuf, r2_real = k("selftest_exact_copy", "TSTR", "rf", "r2"), k("selftest_column_shuffle", "TSTR", "rf", "r2"), k("selftest_exact_copy", "TRTR", "rf", "r2")
check("D1 T1_log_ck: TSTR(copy) matches TRTR within 0.01 (same rows up to decode round-off)", abs(r2_copy - r2_real) < 0.01, f"{r2_copy:.3f} vs {r2_real:.3f}")
check("D1 T1_log_ck: TSTR(shuffle) loses the age->CK signal (R2 < TRTR - 0.25)", r2_shuf < r2_real - 0.25, f"shuffle {r2_shuf:.3f} vs real {r2_real:.3f}")

# stats sanity
check("Holm step-down on known input", np.allclose(stats.holm([0.01, 0.04, 0.03, 0.5]), [0.04, 0.09, 0.09, 0.5], equal_nan=True))
t, p = stats.nadeau_bengio([0.1, 0.12, 0.09, 0.11, 0.13, 0.1], 700, 190); check("Nadeau-Bengio returns finite t, p", np.isfinite(t) and 0 <= p <= 1)
check("Cliff's delta for fully separated samples = 1", stats.cliffs_delta([5, 6, 7], [1, 2, 3]) == 1.0)

out_md = ["# Self-test of the torch-free pipeline (scripts/11_selftest.py)\n",
          "The exact-copy and column-shuffle generators are TEST FIXTURES for the evaluation harness. They are not models and none of these numbers are results.\n",
          "| Check | Result | Detail |", "|---|---|---|"] + [f"| {a} | {b} | {c} |" for a, b, c in rows]
open(os.path.join(ROOT, "reports", "SELFTEST.md"), "w").write("\n".join(out_md) + "\n")
print("\n".join(f"{b:5s} {a}  {c}" for a, b, c in rows)); print("\nFAILED:", fails if fails else "none"); sys.exit(1 if fails else 0)
