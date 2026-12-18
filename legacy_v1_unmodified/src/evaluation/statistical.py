"""statistical.py — Statistical fidelity checks (mean/std/median/correlations)."""
import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def compare_statistics(real_df, synthetic_df, numeric_columns):
    rows = []
    for col in numeric_columns:
        if col not in real_df.columns or col not in synthetic_df.columns:
            continue
        real_vals = real_df[col].dropna()
        synth_vals = synthetic_df[col].dropna()
        rows.append({
            "feature": col, "real_mean": real_vals.mean(), "synthetic_mean": synth_vals.mean(),
            "real_std": real_vals.std(), "synthetic_std": synth_vals.std(),
            "real_median": real_vals.median(), "synthetic_median": synth_vals.median(),
            "real_min": real_vals.min(), "synthetic_min": synth_vals.min(),
            "real_max": real_vals.max(), "synthetic_max": synth_vals.max(),
        })
    report = pd.DataFrame(rows).set_index("feature")
    report["mean_abs_diff"] = (report["real_mean"] - report["synthetic_mean"]).abs()
    return report.round(3)


def compute_correlation_matrices(real_df, synthetic_df, numeric_columns):
    cols = [c for c in numeric_columns if c in real_df.columns and c in synthetic_df.columns]
    return real_df[cols].corr(), synthetic_df[cols].corr()


def save_correlation_heatmaps(real_corr, synthetic_corr, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(real_corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=axes[0], cbar=False)
    axes[0].set_title("Real Data — Feature Correlations")
    sns.heatmap(synthetic_corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=axes[1])
    axes[1].set_title("Synthetic Data — Feature Correlations")
    plt.tight_layout(); plt.savefig(out_path); plt.close()
