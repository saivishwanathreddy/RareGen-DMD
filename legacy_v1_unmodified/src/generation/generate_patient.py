"""
generate_patient.py — Synthetic Patient Generation
--------------------------------------------------------------------
Generates synthetic patients from any of the project's trained models
and converts the raw (scaled/one-hot) network output back into
realistic, human-readable patient records.

Run it with:
    python src/generation/generate_patient.py
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.paths import get_path, create_dir  # noqa: E402
from src.utils.config import load_config, get_device  # noqa: E402

# NOTE: torch and the model classes are deliberately imported INSIDE each
# generate_*() function below, not at module level, so the pure-pandas
# decode/filter helpers in this file can be imported and tested in any
# environment, even one without PyTorch installed.


def load_preprocessing_artifacts():
    artifacts_dir = get_path("models", "preprocessing")
    return {
        "clinical_scaler": joblib.load(os.path.join(artifacts_dir, "clinical_scaler.pkl")),
        "genetic_onehot_encoder": joblib.load(os.path.join(artifacts_dir, "genetic_onehot_encoder.pkl")),
        "genetic_numeric_scaler": joblib.load(os.path.join(artifacts_dir, "genetic_numeric_scaler.pkl")),
    }


def decode_clinical(raw_clinical: np.ndarray, clinical_scaler) -> pd.DataFrame:
    numeric_part = raw_clinical[:, :4]
    ambulatory_part = raw_clinical[:, 4]
    real_numeric = clinical_scaler.inverse_transform(numeric_part)
    df = pd.DataFrame(real_numeric, columns=[
        "age", "ck_level", "mri_score_placeholder", "functional_score_placeholder"
    ])
    df["age"] = df["age"].round().clip(lower=4, upper=18).astype(int)
    df["ck_level"] = df["ck_level"].round().clip(lower=1000).astype(int)
    df["mri_score_placeholder"] = df["mri_score_placeholder"].round(2).clip(lower=0, upper=4)
    df["functional_score_placeholder"] = df["functional_score_placeholder"].round(1).clip(lower=0, upper=34)
    df["ambulatory_status"] = np.round(np.clip(ambulatory_part, 0, 1)).astype(int)
    return df


def decode_full_genetic(raw_genetic: np.ndarray, onehot_encoder, numeric_scaler) -> pd.DataFrame:
    block_sizes = [len(cats) for cats in onehot_encoder.categories_]
    onehot_dim = sum(block_sizes)
    onehot_part = raw_genetic[:, :onehot_dim]
    numeric_part = raw_genetic[:, onehot_dim:onehot_dim + 1]

    clean_onehot = np.zeros_like(onehot_part)
    start = 0
    for size in block_sizes:
        block = onehot_part[:, start:start + size]
        winners = np.argmax(block, axis=1)
        clean_onehot[np.arange(block.shape[0]), start + winners] = 1
        start += size

    decoded_categorical = onehot_encoder.inverse_transform(clean_onehot)
    exon_real = numeric_scaler.inverse_transform(numeric_part)
    exon_real = np.clip(np.round(exon_real), 1, 79).astype(int).flatten()

    return pd.DataFrame({
        "mutation_type": decoded_categorical[:, 0],
        "mutation_category": decoded_categorical[:, 1],
        "exon_information_placeholder": exon_real,
    })


def decode_coarse_genetic(raw_combined_tail: np.ndarray, category_names, numeric_scaler) -> pd.DataFrame:
    category_part = raw_combined_tail[:, :4]
    numeric_part = raw_combined_tail[:, 4:5]
    winners = np.argmax(category_part, axis=1)
    categories = [category_names[w] for w in winners]
    exon_real = numeric_scaler.inverse_transform(numeric_part)
    exon_real = np.clip(np.round(exon_real), 1, 79).astype(int).flatten()
    return pd.DataFrame({"mutation_category": categories, "exon_information_placeholder": exon_real})


def save_generated_images(raw_images: np.ndarray, out_dir: str, prefix: str = "synthetic") -> list:
    create_dir(out_dir)
    canvas_size = 128
    paths = []
    for i in range(raw_images.shape[0]):
        arr = raw_images[i]
        if arr.ndim == 3:
            arr = arr[0]
        arr = np.clip(arr, 0, 1)
        pixels = (arr * 255).astype(np.uint8)
        img = Image.fromarray(pixels, mode="L").convert("RGB")
        img = img.resize((canvas_size, canvas_size), resample=Image.NEAREST)
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, canvas_size - 30, canvas_size, canvas_size], fill=(0, 0, 0))
        draw.text((4, canvas_size - 27), "SYNTHETIC IMAGE", fill=(0, 255, 255))
        draw.text((4, canvas_size - 15), "NOT A REAL MRI", fill=(0, 255, 255))
        path = os.path.join(out_dir, f"{prefix}_{i + 1:03d}.png")
        img.save(path)
        paths.append(path)
    return paths


def apply_condition_filter(df: pd.DataFrame, condition: dict) -> pd.DataFrame:
    mask = pd.Series(True, index=df.index)
    recognized = {"age_min", "age_max", "mutation_category", "ambulatory_status"}
    for key in condition:
        if key not in recognized:
            print(f"Warning: condition key '{key}' is not recognized. Recognized keys: {sorted(recognized)}")
    if "age_min" in condition and "age" in df.columns:
        mask &= df["age"] >= condition["age_min"]
    if "age_max" in condition and "age" in df.columns:
        mask &= df["age"] <= condition["age_max"]
    if "mutation_category" in condition and "mutation_category" in df.columns:
        mask &= df["mutation_category"] == condition["mutation_category"]
    if "ambulatory_status" in condition and "ambulatory_status" in df.columns:
        mask &= df["ambulatory_status"] == condition["ambulatory_status"]
    return df[mask].reset_index(drop=True)


def _oversampled_generate(raw_generate_fn, decode_fn, num_samples: int, condition: dict = None, max_oversample: int = 20):
    if condition is None:
        return decode_fn(raw_generate_fn(num_samples))
    collected = pd.DataFrame()
    batch_size = num_samples * 3
    total_tried = 0
    while len(collected) < num_samples and total_tried < num_samples * max_oversample:
        decoded = decode_fn(raw_generate_fn(batch_size))
        filtered = apply_condition_filter(decoded, condition)
        collected = pd.concat([collected, filtered], ignore_index=True)
        total_tried += batch_size
        batch_size *= 2
    if len(collected) < num_samples:
        print(f"Warning: only found {len(collected)}/{num_samples} samples matching {condition} after generating {total_tried} candidates.")
    return collected.head(num_samples).reset_index(drop=True)


def generate_baseline(num_samples: int = 10) -> pd.DataFrame:
    import torch
    from src.models.autoencoder import Autoencoder
    config = load_config()
    device = get_device(config["project"]["device"])
    checkpoint = torch.load(get_path("models", "baseline", "autoencoder.pth"), map_location=device)
    model = Autoencoder(input_dim=checkpoint["input_dim"], hidden_dim=config["model"]["baseline_hidden_dim"],
                         latent_dim=config["model"]["baseline_latent_dim"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    raw = model.generate(num_samples).cpu().numpy()
    artifacts = load_preprocessing_artifacts()
    clinical_df = decode_clinical(raw[:, 0:5], artifacts["clinical_scaler"])
    category_names = artifacts["genetic_onehot_encoder"].categories_[1]
    genetic_df = decode_coarse_genetic(raw[:, 5:10], category_names, artifacts["genetic_numeric_scaler"])
    patients = pd.concat([clinical_df, genetic_df], axis=1)
    patients.insert(0, "patient_id", [f"SYN-BASE-{i+1:03d}" for i in range(len(patients))])
    patients["generation_model"] = "Baseline Autoencoder"
    return patients


def generate_vae(num_samples: int = 10) -> pd.DataFrame:
    import torch
    from src.models.vae import VAE
    config = load_config()
    device = get_device(config["project"]["device"])
    checkpoint = torch.load(get_path("models", "vae", "vae.pth"), map_location=device)
    model = VAE(input_dim=checkpoint["input_dim"], hidden_dim=config["model"]["vae_hidden_dim"],
                latent_dim=config["model"]["vae_latent_dim"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    raw = model.generate(num_samples).cpu().numpy()
    artifacts = load_preprocessing_artifacts()
    clinical_df = decode_clinical(raw[:, 0:5], artifacts["clinical_scaler"])
    category_names = artifacts["genetic_onehot_encoder"].categories_[1]
    genetic_df = decode_coarse_genetic(raw[:, 5:10], category_names, artifacts["genetic_numeric_scaler"])
    patients = pd.concat([clinical_df, genetic_df], axis=1)
    patients.insert(0, "patient_id", [f"SYN-VAE-{i+1:03d}" for i in range(len(patients))])
    patients["generation_model"] = "VAE"
    return patients


def generate_multimodal(num_samples: int = 10, save_images: bool = True) -> pd.DataFrame:
    import torch
    from src.models.multimodal_model import MultimodalAutoencoder
    config = load_config()
    device = get_device(config["project"]["device"])
    checkpoint = torch.load(get_path("models", "multimodal", "multimodal_autoencoder.pth"), map_location=device)
    model_cfg = config["model"]
    model = MultimodalAutoencoder(
        clinical_dim=checkpoint["clinical_dim"], genetic_dim=checkpoint["genetic_dim"], image_size=checkpoint["image_size"],
        clinical_hidden_dim=model_cfg["clinical_hidden_dim"], genetic_hidden_dim=model_cfg["genetic_hidden_dim"],
        image_conv1_channels=model_cfg["image_conv1_channels"], image_conv2_channels=model_cfg["image_conv2_channels"],
        embedding_dim=model_cfg["clinical_embedding_dim"], fusion_hidden_dim=model_cfg["fusion_hidden_dim"],
        latent_dim=model_cfg["fusion_latent_dim"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    clinical_recon, genetic_recon, image_recon = model.generate(num_samples)
    artifacts = load_preprocessing_artifacts()
    clinical_df = decode_clinical(clinical_recon.cpu().numpy(), artifacts["clinical_scaler"])
    genetic_df = decode_full_genetic(genetic_recon.cpu().numpy(), artifacts["genetic_onehot_encoder"], artifacts["genetic_numeric_scaler"])
    patients = pd.concat([clinical_df, genetic_df], axis=1)
    patients.insert(0, "patient_id", [f"SYN-MM-{i+1:03d}" for i in range(len(patients))])
    patients["generation_model"] = "Multimodal Fusion Baseline"
    if save_images:
        image_dir = get_path("outputs", "generated", "images")
        patients["image_path"] = save_generated_images(image_recon.cpu().numpy(), image_dir, prefix="mm")
    return patients


def generate_latent_diffusion(num_samples: int = 10, condition: dict = None) -> pd.DataFrame:
    import torch
    from src.models.vae import VAE
    from src.models.diffusion import LatentDiffusion
    config = load_config()
    device = get_device(config["project"]["device"])
    diffusion_ckpt = torch.load(get_path("models", "diffusion", "latent_diffusion.pth"), map_location=device)
    diffusion_model = LatentDiffusion(latent_dim=diffusion_ckpt["latent_dim"], timesteps=diffusion_ckpt["timesteps"],
                                        beta_start=diffusion_ckpt["beta_start"], beta_end=diffusion_ckpt["beta_end"],
                                        time_embedding_dim=diffusion_ckpt["time_embedding_dim"], hidden_dim=diffusion_ckpt["hidden_dim"]).to(device)
    diffusion_model.load_state_dict(diffusion_ckpt["state_dict"])
    diffusion_model.eval()
    vae_ckpt = torch.load(get_path("models", "vae", "vae.pth"), map_location=device)
    vae_model = VAE(input_dim=vae_ckpt["input_dim"], hidden_dim=config["model"]["vae_hidden_dim"],
                     latent_dim=config["model"]["vae_latent_dim"]).to(device)
    vae_model.load_state_dict(vae_ckpt["state_dict"])
    vae_model.eval()
    artifacts = load_preprocessing_artifacts()
    category_names = artifacts["genetic_onehot_encoder"].categories_[1]

    def raw_generate(n):
        with torch.no_grad():
            return vae_model.decode(diffusion_model.sample(n, device=device)).cpu().numpy()

    def decode(raw):
        clinical_df = decode_clinical(raw[:, 0:5], artifacts["clinical_scaler"])
        genetic_df = decode_coarse_genetic(raw[:, 5:10], category_names, artifacts["genetic_numeric_scaler"])
        return pd.concat([clinical_df, genetic_df], axis=1)

    patients = _oversampled_generate(raw_generate, decode, num_samples, condition)
    patients.insert(0, "patient_id", [f"SYN-DIFF-{i+1:03d}" for i in range(len(patients))])
    patients["generation_model"] = "Latent Diffusion"
    return patients


def generate_multimodal_diffusion(num_samples: int = 10, condition: dict = None, save_images: bool = True) -> pd.DataFrame:
    import torch
    from src.models.multimodal_model import MultimodalAutoencoder
    from src.models.diffusion import LatentDiffusion
    config = load_config()
    device = get_device(config["project"]["device"])
    diffusion_ckpt = torch.load(get_path("models", "diffusion", "multimodal_diffusion.pth"), map_location=device)
    diffusion_model = LatentDiffusion(latent_dim=diffusion_ckpt["latent_dim"], timesteps=diffusion_ckpt["timesteps"],
                                        beta_start=diffusion_ckpt["beta_start"], beta_end=diffusion_ckpt["beta_end"],
                                        time_embedding_dim=diffusion_ckpt["time_embedding_dim"], hidden_dim=diffusion_ckpt["hidden_dim"]).to(device)
    diffusion_model.load_state_dict(diffusion_ckpt["state_dict"])
    diffusion_model.eval()
    mm_ckpt = torch.load(get_path("models", "multimodal", "multimodal_autoencoder.pth"), map_location=device)
    model_cfg = config["model"]
    mm_model = MultimodalAutoencoder(
        clinical_dim=mm_ckpt["clinical_dim"], genetic_dim=mm_ckpt["genetic_dim"], image_size=mm_ckpt["image_size"],
        clinical_hidden_dim=model_cfg["clinical_hidden_dim"], genetic_hidden_dim=model_cfg["genetic_hidden_dim"],
        image_conv1_channels=model_cfg["image_conv1_channels"], image_conv2_channels=model_cfg["image_conv2_channels"],
        embedding_dim=model_cfg["clinical_embedding_dim"], fusion_hidden_dim=model_cfg["fusion_hidden_dim"],
        latent_dim=model_cfg["fusion_latent_dim"],
    ).to(device)
    mm_model.load_state_dict(mm_ckpt["state_dict"])
    mm_model.eval()
    artifacts = load_preprocessing_artifacts()
    generated_images_holder = {}

    def raw_generate(n):
        with torch.no_grad():
            latents = diffusion_model.sample(n, device=device)
            clinical_recon, genetic_recon, image_recon = mm_model.decode(latents)
        generated_images_holder["images"] = image_recon.cpu().numpy()
        return np.concatenate([clinical_recon.cpu().numpy(), genetic_recon.cpu().numpy()], axis=1)

    clinical_dim = mm_ckpt["clinical_dim"]

    def decode(raw):
        clinical_df = decode_clinical(raw[:, :clinical_dim], artifacts["clinical_scaler"])
        genetic_df = decode_full_genetic(raw[:, clinical_dim:], artifacts["genetic_onehot_encoder"], artifacts["genetic_numeric_scaler"])
        return pd.concat([clinical_df, genetic_df], axis=1)

    if condition is None:
        patients = decode(raw_generate(num_samples))
        images = generated_images_holder["images"]
    else:
        collected, collected_images = pd.DataFrame(), []
        batch_size, total_tried, max_oversample = num_samples * 3, 0, 20
        while len(collected) < num_samples and total_tried < num_samples * max_oversample:
            decoded = decode(raw_generate(batch_size))
            mask = apply_condition_filter(decoded, condition).index
            collected = pd.concat([collected, decoded.loc[mask]], ignore_index=True)
            collected_images.extend([generated_images_holder["images"][i] for i in mask])
            total_tried += batch_size
            batch_size *= 2
        patients = collected.head(num_samples).reset_index(drop=True)
        images = np.stack(collected_images[:num_samples]) if collected_images else np.zeros((0, 1, 32, 32))

    patients.insert(0, "patient_id", [f"SYN-RAREGEN-{i+1:03d}" for i in range(len(patients))])
    patients["generation_model"] = "RareGen-DMD Multimodal Diffusion"
    if save_images and len(patients) > 0:
        image_dir = get_path("outputs", "generated", "images")
        patients["image_path"] = save_generated_images(images, image_dir, prefix="raregen")
    return patients


def _try_generate(name, fn, *args, **kwargs):
    try:
        df = fn(*args, **kwargs)
        out_path = get_path("outputs", "generated", f"{name}_synthetic_patients.csv")
        create_dir(os.path.dirname(out_path))
        df.to_csv(out_path, index=False)
        print(f"[{name}] Generated {len(df)} patients -> {out_path}")
        return df
    except FileNotFoundError as e:
        print(f"[{name}] Skipped — model not trained yet. ({e})\n")
        return None


if __name__ == "__main__":
    config = load_config()
    n = config["generation"]["num_synthetic_patients"]
    print(f"Generating {n} synthetic patients from every trained model...\n")
    _try_generate("baseline", generate_baseline, n)
    _try_generate("vae", generate_vae, n)
    _try_generate("multimodal", generate_multimodal, n)
    _try_generate("latent_diffusion", generate_latent_diffusion, n)
    _try_generate("raregen_multimodal_diffusion", generate_multimodal_diffusion, n)
