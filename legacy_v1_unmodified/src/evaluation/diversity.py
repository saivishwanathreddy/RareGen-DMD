"""diversity.py — pairwise distances, duplicate rate, variance."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.preprocessing import StandardScaler


def _standardize(df, numeric_columns):
    cols = [c for c in numeric_columns if c in df.columns]
    return StandardScaler().fit_transform(df[cols])


def pairwise_distance_stats(df, numeric_columns):
    if len(df) < 2:
        return {"mean_pairwise_distance": None, "min_pairwise_distance": None, "max_pairwise_distance": None}
    scaled = _standardize(df, numeric_columns)
    distances = pdist(scaled, metric="euclidean")
    return {"mean_pairwise_distance": round(float(distances.mean()), 4),
            "min_pairwise_distance": round(float(distances.min()), 4),
            "max_pairwise_distance": round(float(distances.max()), 4)}


def duplicate_rate(df, numeric_columns, decimals=1):
    cols = [c for c in numeric_columns if c in df.columns]
    rounded = df[cols].round(decimals)
    return round(rounded.duplicated(keep="first").sum() / len(df), 4) if len(df) > 0 else 0.0


def feature_variance(df, numeric_columns):
    cols = [c for c in numeric_columns if c in df.columns]
    return df[cols].var().round(4)


def diversity_report(real_df, synthetic_df, numeric_columns):
    return {
        "real_pairwise_distances": pairwise_distance_stats(real_df, numeric_columns),
        "synthetic_pairwise_distances": pairwise_distance_stats(synthetic_df, numeric_columns),
        "synthetic_duplicate_rate": duplicate_rate(synthetic_df, numeric_columns),
        "real_feature_variance": feature_variance(real_df, numeric_columns).to_dict(),
        "synthetic_feature_variance": feature_variance(synthetic_df, numeric_columns).to_dict(),
    }
