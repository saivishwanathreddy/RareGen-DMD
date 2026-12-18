"""fidelity.py — Distribution & categorical similarity (KS, Wasserstein, TVD)."""
import pandas as pd
from scipy import stats

SMALL_SAMPLE_THRESHOLD = 30


def distribution_similarity(real_df, synthetic_df, numeric_columns):
    rows = []
    for col in numeric_columns:
        if col not in real_df.columns or col not in synthetic_df.columns:
            continue
        real_vals = real_df[col].dropna().values
        synth_vals = synthetic_df[col].dropna().values
        ks_stat, ks_pvalue = stats.ks_2samp(real_vals, synth_vals)
        wasserstein = stats.wasserstein_distance(real_vals, synth_vals)
        rows.append({
            "feature": col, "ks_statistic": round(ks_stat, 4), "ks_pvalue": round(ks_pvalue, 4),
            "wasserstein_distance": round(wasserstein, 4),
            "sample_size_warning": f"n_real={len(real_vals)}, n_synthetic={len(synth_vals)} — "
                f"{'below recommended threshold' if min(len(real_vals), len(synth_vals)) < SMALL_SAMPLE_THRESHOLD else 'OK'}",
        })
    return pd.DataFrame(rows).set_index("feature")


def categorical_similarity(real_df, synthetic_df, categorical_column):
    real_props = real_df[categorical_column].value_counts(normalize=True)
    synth_props = synthetic_df[categorical_column].value_counts(normalize=True)
    all_categories = sorted(set(real_props.index) | set(synth_props.index))
    comparison = pd.DataFrame({
        "real_proportion": [round(real_props.get(c, 0.0), 3) for c in all_categories],
        "synthetic_proportion": [round(synth_props.get(c, 0.0), 3) for c in all_categories],
    }, index=all_categories)
    comparison.index.name = categorical_column
    tvd = 0.5 * (comparison["real_proportion"] - comparison["synthetic_proportion"]).abs().sum()
    comparison.attrs["total_variation_distance"] = round(tvd, 4)
    return comparison
