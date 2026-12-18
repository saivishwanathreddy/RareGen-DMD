"""utility.py — downstream utility: real vs synthetic vs combined classifier accuracy."""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

MIN_TRAIN_SIZE, MIN_TEST_SIZE, MIN_SYNTHETIC_SIZE = 50, 15, 15


def downstream_utility_experiment(real_df, synthetic_df, feature_columns, target_column, test_size=0.3, random_state=42):
    stratify = real_df[target_column] if real_df[target_column].nunique() > 1 else None
    real_train, real_test = train_test_split(real_df, test_size=test_size, random_state=random_state, stratify=stratify)
    X_test, y_test = real_test[feature_columns], real_test[target_column]

    def _train_and_score(train_df):
        if train_df[target_column].nunique() < 2:
            return None
        model = LogisticRegression(max_iter=1000)
        model.fit(train_df[feature_columns], train_df[target_column])
        return round(accuracy_score(y_test, model.predict(X_test)), 4)

    combined_train = pd.concat([real_train, synthetic_df], ignore_index=True)
    results = {
        "accuracy_trained_on_real": _train_and_score(real_train),
        "accuracy_trained_on_synthetic": _train_and_score(synthetic_df),
        "accuracy_trained_on_real_plus_synthetic": _train_and_score(combined_train),
        "real_train_size": len(real_train), "real_test_size": len(real_test),
        "synthetic_size": len(synthetic_df), "target_column": target_column,
    }
    is_too_small = len(real_train) < MIN_TRAIN_SIZE or len(real_test) < MIN_TEST_SIZE or len(synthetic_df) < MIN_SYNTHETIC_SIZE
    results["status"] = ("Demonstration-only / insufficient data for meaningful utility evaluation."
                          if is_too_small else "Sample sizes meet the minimum thresholds.")
    return results
