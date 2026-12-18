"""preprocess.py (multimodal) — unchanged from original build."""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.paths import get_path, create_dir
from src.utils.config import load_config

CLINICAL_NUMERIC_COLUMNS = ["age", "ck_level", "mri_score_placeholder", "functional_score_placeholder"]
CLINICAL_BINARY_COLUMN = "ambulatory_status"
GENETIC_CATEGORICAL_COLUMNS = ["mutation_type", "mutation_category"]
GENETIC_NUMERIC_COLUMNS = ["exon_information_placeholder"]


def preprocess_clinical(clinical_df, artifacts_dir):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(clinical_df[CLINICAL_NUMERIC_COLUMNS])
    processed = pd.DataFrame(scaled, columns=CLINICAL_NUMERIC_COLUMNS)
    processed.insert(0, "patient_id", clinical_df["patient_id"].values)
    processed[CLINICAL_BINARY_COLUMN] = clinical_df[CLINICAL_BINARY_COLUMN].values
    joblib.dump(scaler, os.path.join(artifacts_dir, "clinical_scaler.pkl"))
    return processed, scaler


def preprocess_genetic(genetic_df, artifacts_dir):
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    one_hot = encoder.fit_transform(genetic_df[GENETIC_CATEGORICAL_COLUMNS])
    one_hot_columns = encoder.get_feature_names_out(GENETIC_CATEGORICAL_COLUMNS)
    one_hot_df = pd.DataFrame(one_hot, columns=one_hot_columns)
    numeric_scaler = StandardScaler()
    numeric_scaled = numeric_scaler.fit_transform(genetic_df[GENETIC_NUMERIC_COLUMNS])
    numeric_df = pd.DataFrame(numeric_scaled, columns=GENETIC_NUMERIC_COLUMNS)
    processed = pd.concat([genetic_df[["patient_id"]].reset_index(drop=True),
                            one_hot_df.reset_index(drop=True), numeric_df.reset_index(drop=True)], axis=1)
    joblib.dump(encoder, os.path.join(artifacts_dir, "genetic_onehot_encoder.pkl"))
    joblib.dump(numeric_scaler, os.path.join(artifacts_dir, "genetic_numeric_scaler.pkl"))
    return processed, encoder, numeric_scaler


def load_and_normalize_image(image_path, image_size):
    img = Image.open(image_path).convert("L")
    img = img.resize((image_size, image_size))
    return np.asarray(img, dtype=np.float32) / 255.0


def preprocess_images(genetic_df, images_dir, image_size):
    images = [load_and_normalize_image(os.path.join(images_dir, f"{pid}.png"), image_size)
              for pid in genetic_df["patient_id"]]
    return np.stack(images, axis=0)


def preprocess():
    config = load_config()
    dummy_dir = get_path(config["data"]["dummy_dir"])
    processed_dir = get_path(config["data"]["processed_dir"])
    artifacts_dir = get_path("models", "preprocessing")
    create_dir(processed_dir)
    create_dir(artifacts_dir)

    clinical_df = pd.read_csv(os.path.join(dummy_dir, "clinical.csv"))
    genetic_df = pd.read_csv(os.path.join(dummy_dir, "genetic.csv"))
    images_dir = os.path.join(dummy_dir, "images")

    print("Raw data loaded.")
    print(f"  Clinical shape: {clinical_df.shape}")
    print(f"  Genetic shape:  {genetic_df.shape}")
    print(f"  Images found:   {len(os.listdir(images_dir))} files in {images_dir}\n")

    clinical_processed, _ = preprocess_clinical(clinical_df, artifacts_dir)
    genetic_processed, _, _ = preprocess_genetic(genetic_df, artifacts_dir)
    image_array = preprocess_images(genetic_df, images_dir, config["data"]["image_size"])

    clinical_processed.to_csv(os.path.join(processed_dir, "processed_clinical.csv"), index=False)
    genetic_processed.to_csv(os.path.join(processed_dir, "processed_genetic.csv"), index=False)
    np.save(os.path.join(processed_dir, "processed_images.npy"), image_array)

    category_cols = [c for c in genetic_processed.columns if c.startswith("mutation_category_")]
    combined = clinical_processed.merge(
        genetic_processed[["patient_id"] + category_cols + GENETIC_NUMERIC_COLUMNS], on="patient_id", how="inner")
    combined.to_csv(os.path.join(processed_dir, "processed_combined.csv"), index=False)

    print(f"Processed clinical shape: {clinical_processed.shape}")
    print(f"Processed genetic shape:  {genetic_processed.shape}")
    print(f"Processed images array shape: {image_array.shape}")
    print(f"Combined tabular shape (for baseline/VAE): {combined.shape}")
    print(f"Saved preprocessing artifacts to: {artifacts_dir}")
    return combined


if __name__ == "__main__":
    preprocess()
