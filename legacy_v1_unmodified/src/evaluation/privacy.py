"""privacy.py — Basic Memorization/Similarity Check. NOT differential privacy."""
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def nearest_neighbor_similarity_check(real_df, synthetic_df, numeric_columns, close_threshold_percentile=5.0):
    cols = [c for c in numeric_columns if c in real_df.columns and c in synthetic_df.columns]
    scaler = StandardScaler().fit(real_df[cols])
    real_scaled = scaler.transform(real_df[cols])
    synthetic_scaled = scaler.transform(synthetic_df[cols])

    nn_real = NearestNeighbors(n_neighbors=1).fit(real_scaled)
    nearest_distances, _ = nn_real.kneighbors(synthetic_scaled)
    nearest_distances = nearest_distances[:, 0]

    nn_self = NearestNeighbors(n_neighbors=min(2, len(real_df))).fit(real_scaled)
    self_distances, _ = nn_self.kneighbors(real_scaled)
    real_to_real_spacing = self_distances[:, 1] if self_distances.shape[1] > 1 else np.array([0.0])

    threshold = float(np.percentile(real_to_real_spacing, close_threshold_percentile))
    flagged = nearest_distances < threshold

    per_sample_report = pd.DataFrame({
        "synthetic_row_index": range(len(synthetic_df)),
        "nearest_real_distance": nearest_distances.round(4),
        "possible_memorization_flag": flagged,
    })
    summary = {
        "mean_nearest_real_distance": round(float(nearest_distances.mean()), 4),
        "min_nearest_real_distance": round(float(nearest_distances.min()), 4),
        "typical_real_to_real_spacing": round(float(real_to_real_spacing.mean()), 4),
        "num_flagged": int(flagged.sum()),
        "flagged_fraction": round(float(flagged.mean()), 4) if len(flagged) > 0 else 0.0,
        "disclaimer": "This is a BASIC MEMORIZATION/SIMILARITY CHECK, not differential privacy or a formal guarantee.",
    }
    return per_sample_report, summary
