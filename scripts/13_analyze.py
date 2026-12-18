"""
13_analyze.py -- aggregate run results and apply the FROZEN statistics (protocol.evaluation.statistics).

  python scripts/13_analyze.py --results evaluation/results_long.csv --out evaluation

Unit of analysis = split (generator seeds averaged inside a split). Paired contrasts use only splits present for BOTH models.
Reports mean, SD, n_splits, seeds; Nadeau-Bengio corrected two-sided p, Holm-adjusted within each (dataset, metric family), Cohen dz,
Cliff's delta, and a 95% percentile bootstrap CI of the paired difference. No superiority statement is generated automatically:
'supported' requires Holm p < 0.05 AND |dz| >= 0.5 AND the bootstrap CI excluding 0.
"""
import argparse, json, os, sys, itertools
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from raregen.evaluation import stats
from raregen.protocol import load_protocol, load_splits

LOWER_BETTER = {"ks_mean", "ks_max", "wasserstein_std_mean", "categorical_tvd_mean", "corr_rmse", "missing_rate_absdiff_mean", "mae", "rmse"}
TEST_FAMILIES = {"utility", "fidelity_vs_test"}       # privacy / consistency / reference are descriptive only (no significance tests)
ABLATION = [("S1_autoencoder", "S2_vae"), ("S2_vae", "S3_clinical_genetic_fusion"), ("S3_clinical_genetic_fusion", "S4_latent_diffusion"),
            ("S2_vae", "S4_latent_diffusion"), ("S3_clinical_genetic_fusion", "S5_fusion_latent_diffusion"), ("S4_latent_diffusion", "S5_fusion_latent_diffusion")]
BASES = ["GaussianCopula", "CTGAN", "TVAE", "TabDDPM"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--contrasts", nargs="*", default=None, help="model_a:model_b  (tests b - a; default = frozen ablation + stage vs baselines)")
    ap.add_argument("--fold-count-from-protocol", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    proto = load_protocol(verify=False); bseed = proto["seeds"]["bootstrap_seed"]
    R = pd.read_csv(a.results, keep_default_na=False)
    R["value"] = pd.to_numeric(R["value"], errors="coerce")
    for c in ("target", "predictor", "scheme"): R[c] = R[c].replace("", "-")
    key = ["dataset", "family", "name", "target", "predictor", "scheme"]
    # seeds averaged within split
    S = R.groupby(key + ["model", "split", "repeat", "fold"], as_index=False)["value"].mean()
    seeds = R.groupby(["dataset", "model"])["gen_seed"].apply(lambda s: sorted(s.unique().tolist())).to_dict()
    summ = S.groupby(key + ["model"]).agg(mean=("value", "mean"), sd=("value", lambda v: v.std(ddof=1)), n_splits=("value", "size")).reset_index()
    summ["gen_seeds"] = [seeds.get((d, m)) for d, m in zip(summ.dataset, summ.model)]
    ci = S.groupby(key + ["model"])["value"].apply(lambda v: stats.bootstrap_ci(v.values, bseed)).reset_index()
    summ["ci95_low"] = [c[0] for c in ci["value"]]; summ["ci95_high"] = [c[1] for c in ci["value"]]
    summ.to_csv(os.path.join(a.out, "summary_by_model.csv"), index=False)

    models = sorted(S.model.unique())
    if a.contrasts: pairs = [tuple(c.split(":")) for c in a.contrasts]
    else:
        pairs = list(ABLATION) + [(b, s) for s in ("S4_latent_diffusion", "S5_fusion_latent_diffusion") for b in BASES]
    pairs = [(x, y) for x, y in pairs if x in models and y in models]
    rows = []
    for k, g in S[S.family.isin(TEST_FAMILIES)].groupby(key):
        piv = g.pivot_table(index=["repeat", "fold"], columns="model", values="value")
        if k[1] == "utility" and k[5] != "TSTR": continue          # TRTR / trivial baseline are references, not competing models
        for x, y in pairs:
            if x not in piv or y not in piv: continue
            d = (piv[y] - piv[x]).dropna()
            if len(d) < 3: continue
            ds = k[0]; f = proto["datasets"][ds]["folds"]
            n_test = max(1, round(proto["datasets"][ds]["n_rows"] / f["n_splits"])); n_train = round(proto["datasets"][ds]["n_rows"] * (1 - 1 / f["n_splits"]) * (1 - f["val_fraction"]))
            t, p = stats.nadeau_bengio(d.values, n_train, n_test); lo, hi = stats.bootstrap_ci(d.values, bseed)
            better = -1 if k[2] in LOWER_BETTER else 1
            rows.append(dict(zip(key, k), model_a=x, model_b=y, n_paired_splits=len(d), mean_diff_b_minus_a=d.mean(), improvement_direction=("b better if diff<0" if better < 0 else "b better if diff>0"),
                             nb_t=t, p=p, cohen_dz=stats.cohen_dz(d.values), cliffs_delta=stats.cliffs_delta(piv.loc[d.index, y].values, piv.loc[d.index, x].values), ci95_low=lo, ci95_high=hi, _better=better))
    C = pd.DataFrame(rows)
    if len(C):
        C["p_holm"] = np.nan
        for _, idx in C.groupby(["dataset", "family", "name"]).groups.items():
            C.loc[idx, "p_holm"] = stats.holm(C.loc[idx, "p"].values)
        imp_lo = np.where(C._better > 0, C.ci95_low, -C.ci95_high)                 # CI of the improvement (b better -> positive)
        C["supported_b_better"] = (C.p_holm < 0.05) & ((C._better * C.cohen_dz) >= 0.5) & (imp_lo > 0)
        C = C.drop(columns="_better")
    C.to_csv(os.path.join(a.out, "paired_contrasts.csv"), index=False)
    print(f"summary rows: {len(summ)} | contrasts: {len(C)} | models: {models}")
    if len(C): print(C[["dataset", "target", "predictor", "scheme", "name", "model_a", "model_b", "n_paired_splits", "mean_diff_b_minus_a", "p", "p_holm", "cohen_dz", "supported_b_better"]].head(20).to_string())


if __name__ == "__main__":
    main()
