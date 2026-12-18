"""
yamamoto_cardiac.py — Track B2: Does genotype predict cardiac outcome?
--------------------------------------------------------------------------
STATUS: RECONSTRUCTED BUT NOT EXECUTED / BLOCKED BY MISSING DATA in this
sandbox. The raw Yamamoto Excel file (with the dystrophin-isoform-
disruption columns this script needs: point63-Dp71, point56-Dp116,
point45-Dp140, point30-Dp260, point1-Dp427) was lost when this sandbox
reset and is not currently recoverable here. This code was written and
genuinely executed earlier in this project's development (see
docs/project_status.md for the real results obtained at that time:
systolic dysfunction model tied baseline accuracy at 63.4% but improved
recall on real events from 0% to 53%; dilation had too few positive
cases (9/162) to model meaningfully) -- but it has NOT been re-run in
this reconstruction, and that earlier result should not be treated as
re-verified until this script is actually executed again.

TO UNBLOCK: place the real, raw Yamamoto CIRCVG database Excel file at:
    data/real/yamamoto/Yamamoto_CIRCVG_database.xlsx
(the ORIGINAL file with the 'systolic dysfunction' and 'dilation' sheets
and their isoform columns -- NOT the cleaned/consolidated CSV export,
which does not contain those columns). Then run:
    python -m src.real_data_analysis.yamamoto_cardiac

FEATURES: Exon, Age, the 5 isoform-disruption indicators, mutation type
(one-hot). TARGETS: 'event' in each of the 162-patient sheets, evaluated
separately. Never merged with ClinVar, Under-2, or the synthetic pipeline.
"""
import os
import sys

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import OneHotEncoder

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.paths import get_path

YAMAMOTO_RAW_XLSX = get_path("data", "real", "yamamoto", "Yamamoto_CIRCVG_database.xlsx")
ISOFORM_COLUMNS = ["point63- Dp71", "point56- Dp116", "point45- Dp140", "point30-  Dp260", "point1-  Dp427"]


def load_sheet(sheet_name: str) -> pd.DataFrame:
    if not os.path.exists(YAMAMOTO_RAW_XLSX):
        raise FileNotFoundError(
            f"BLOCKED: could not find the real raw Yamamoto Excel file at {YAMAMOTO_RAW_XLSX}\n"
            "This script needs the ORIGINAL raw file (with isoform-disruption columns), "
            "not the cleaned/consolidated CSV export. See this module's docstring for details.\n"
            "This is a real, verified DMD cardiac dataset -- do NOT substitute synthetic/dummy "
            "data here to make this run; place the real file instead, or leave this unexecuted."
        )
    return pd.read_excel(YAMAMOTO_RAW_XLSX, sheet_name=sheet_name)


def build_features(df: pd.DataFrame, encoder=None):
    if encoder is None:
        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        type_onehot = encoder.fit_transform(df[["type"]].fillna("missing"))
    else:
        type_onehot = encoder.transform(df[["type"]].fillna("missing"))
    X = np.column_stack([df["Exon"].values, df["Age"].values, df[ISOFORM_COLUMNS].values, type_onehot])
    feature_names = ["Exon", "Age"] + ISOFORM_COLUMNS + [f"type={c}" for c in encoder.categories_[0]]
    return X, encoder, feature_names


def run_one_sheet(sheet_name: str):
    df = load_sheet(sheet_name)
    y = df["event"].values
    X, _, feature_names = build_features(df)
    print(f"SHEET: {sheet_name}  (n={len(df)}, positive rate: {y.mean()*100:.1f}%)")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    majority_class = int(round(y_train.mean()))
    majority_baseline_acc = (y_test == majority_class).mean()
    print(f"Majority-class baseline accuracy: {majority_baseline_acc:.4f}")

    model = RandomForestClassifier(n_estimators=300, random_state=42, class_weight="balanced")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model accuracy: {acc:.4f}  ({'BEATS' if acc > majority_baseline_acc else 'DOES NOT BEAT'} baseline)")
    print(classification_report(y_test, y_pred, target_names=["no_event", "event"], zero_division=0))

    named_importance = sorted(zip(feature_names, model.feature_importances_), key=lambda x: -x[1])
    print("Top feature importances:")
    for fname, imp in named_importance[:6]:
        print(f"  {fname}: {imp:.4f}")
    print()


def run():
    for sheet_name in ["systolic dysfunction", "dilation"]:
        run_one_sheet(sheet_name)


if __name__ == "__main__":
    run()
