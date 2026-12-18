"""
clinvar_pathogenicity.py — Track B1: Real ClinVar pathogenicity classifier
--------------------------------------------------------------------------
Real, standalone classifier trained/evaluated on the verified ClinVar
export (single_gene_clean.csv, n=11,716 DMD variants). Never merged
with Yamamoto, Under-2, or the synthetic pipeline.

Predicts ClinVar's OWN existing classification from variant type +
molecular consequence -- not an independent biological discovery.

Place the real, verified file at:
    data/real/clinvar/DMD_ClinVar_single_gene_clean.csv

Run it with:
    python -m src.real_data_analysis.clinvar_pathogenicity
"""
import os
import sys

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import OneHotEncoder

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.paths import get_path

CLINVAR_PATH = get_path("data", "real", "clinvar", "DMD_ClinVar_single_gene_clean.csv")
PATHOGENIC_LEANING = ["pathogenic", "likely_pathogenic", "pathogenic_likely_pathogenic"]
BENIGN_LEANING = ["benign", "likely_benign", "benign_likely_benign"]
TOP_N_CONSEQUENCES = 10


def load_and_label(path: str = CLINVAR_PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find the real ClinVar export at {path}\n"
            "This must be the verified, real DMD_ClinVar_single_gene_clean.csv file "
            "(NOT synthetic data) -- place your copy at that exact path."
        )
    df = pd.read_csv(path, low_memory=False)
    labeled = df[df["pathogenicity_group"].isin(PATHOGENIC_LEANING + BENIGN_LEANING)].copy()
    labeled["target"] = labeled["pathogenicity_group"].isin(PATHOGENIC_LEANING).astype(int)
    excluded = len(df) - len(labeled)
    print(f"Total variants: {len(df)}")
    print(f"Excluded as genuinely uncertain (VUS/conflicting/unclassified): {excluded} ({excluded/len(df)*100:.1f}%)")
    print(f"Usable, confidently-labeled variants: {len(labeled)} ({len(labeled)/len(df)*100:.1f}%)")
    print(f"Class balance: {labeled['target'].mean()*100:.1f}% pathogenic-leaning\n")
    return labeled


def build_features(labeled: pd.DataFrame):
    top_consequences = labeled["Molecular consequence"].value_counts().head(TOP_N_CONSEQUENCES).index
    labeled = labeled.copy()
    labeled["consequence_bucketed"] = labeled["Molecular consequence"].where(
        labeled["Molecular consequence"].isin(top_consequences), "other")
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    X = encoder.fit_transform(labeled[["Variant type", "consequence_bucketed"]].fillna("missing"))
    return X, labeled["target"].values, encoder


def run():
    labeled = load_and_label()
    X, y, encoder = build_features(labeled)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Train size: {len(X_train)}   Test size: {len(X_test)}\n")

    for name, model in [("Logistic Regression (baseline)", LogisticRegression(max_iter=1000)),
                          ("Random Forest", RandomForestClassifier(n_estimators=200, random_state=42))]:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        print(f"=== {name} ===")
        print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        print(classification_report(y_test, y_pred, target_names=["benign-leaning", "pathogenic-leaning"]))
        print(pd.DataFrame(confusion_matrix(y_test, y_pred),
                            index=["true_benign", "true_pathogenic"], columns=["pred_benign", "pred_pathogenic"]))
        print()


if __name__ == "__main__":
    run()
