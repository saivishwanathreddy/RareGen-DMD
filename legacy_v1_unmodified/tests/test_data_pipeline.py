"""test_data_pipeline.py — tests dummy data generation and preprocessing."""
import numpy as np
import pandas as pd
from src.utils.paths import get_path


def test_dummy_clinical_data_exists_and_has_expected_columns():
    clinical = pd.read_csv(get_path("data", "dummy", "clinical.csv"))
    expected = {"patient_id", "age", "ck_level", "ambulatory_status",
                "mri_score_placeholder", "functional_score_placeholder"}
    assert expected.issubset(set(clinical.columns))


def test_dummy_genetic_data_is_categorical_not_ordinal():
    genetic = pd.read_csv(get_path("data", "dummy", "genetic.csv"))
    import pandas.api.types as ptypes
    assert not ptypes.is_numeric_dtype(genetic["mutation_category"])


def test_processed_genetic_is_one_hot_not_ordinal():
    processed = pd.read_csv(get_path("data", "processed", "processed_genetic.csv"))
    onehot_cols = [c for c in processed.columns if c.startswith("mutation_")]
    assert len(onehot_cols) > 1
    for col in onehot_cols:
        assert set(processed[col].unique()).issubset({0.0, 1.0})


def test_processed_images_shape_matches_config():
    from src.utils.config import load_config
    config = load_config()
    images = np.load(get_path("data", "processed", "processed_images.npy"))
    size = config["data"]["image_size"]
    assert images.shape[1:] == (size, size)
