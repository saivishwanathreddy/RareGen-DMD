"""
under2_walking_age.py — Track B3: Under-2 cohort, mutation/CK vs. walking age
--------------------------------------------------------------------------
Real, standalone regression on the verified Under-2 conservative cohort
(n=211). Never merged with ClinVar, Yamamoto, or the synthetic pipeline.

Place the real, verified file at:
    data/real/under2/Under2_conservative_model_cohort.csv

Run it with:
    python -m src.real_data_analysis.under2_walking_age
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.paths import get_path

UNDER2_PATH = get_path("data", "real", "under2", "Under2_conservative_model_cohort.csv")


def load_and_filter(path: str = UNDER2_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find the real Under-2 cohort at {path}\n"
            "This must be the verified, real Under2_conservative_model_cohort.csv "
            "(NOT synthetic data) -- place your copy at that exact path."
        )
    df = pd.read_csv(path, low_memory=False)
    before = len(df)
    df = df.dropna(subset=["independent_walking_age_months", "mutation_class"])
    print(f"Loaded {before} rows; usable after dropping missing target/mutation_class: {len(df)}")
    return df


def build_features(df: pd.DataFrame):
    ck_missing = df["ck_at_diagnosis_u_l"].isna().astype(int)
    ck_imputed = df["ck_at_diagnosis_u_l"].fillna(df["ck_at_diagnosis_u_l"].median())
    calf_binary = (df["calf_hypertrophy"] == "yes").astype(int)
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    mutation_onehot = encoder.fit_transform(df[["mutation_class"]])
    X = np.column_stack([df["age_at_diagnosis_months"].values, ck_imputed.values, ck_missing.values,
                          calf_binary.values, mutation_onehot])
    feature_names = (["age_at_diagnosis_months", "ck_at_diagnosis_u_l", "ck_was_missing", "calf_hypertrophy"]
                      + [f"mutation={c}" for c in encoder.categories_[0]])
    return X, df["independent_walking_age_months"].values, feature_names


def run():
    df = load_and_filter()
    X, y, feature_names = build_features(df)
    print(f"Target: mean={y.mean():.1f}  std={y.std():.1f}  min={y.min():.0f}  max={y.max():.0f}\n")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    baseline_pred = np.full_like(y_test, y_train.mean(), dtype=float)
    baseline_mae = mean_absolute_error(y_test, baseline_pred)
    print(f"Baseline (predict train mean = {y_train.mean():.1f} months): MAE = {baseline_mae:.2f}\n")

    for name, model in [("Linear Regression", LinearRegression()),
                          ("Random Forest Regressor", RandomForestRegressor(n_estimators=300, random_state=42))]:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        print(f"{name}: MAE={mae:.2f}  R^2={r2:.3f}  ({'BEATS' if mae < baseline_mae else 'DOES NOT BEAT'} baseline)")


if __name__ == "__main__":
    run()
