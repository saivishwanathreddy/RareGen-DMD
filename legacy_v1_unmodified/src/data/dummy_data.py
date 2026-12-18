"""
dummy_data.py — SIMULATED DATA ONLY, calibrated against real ClinVar/Yamamoto/Under-2
distributions (Track A, frozen 2026-09-06). See docs/project_status.md for the full
before/after/real calibration report.
"""
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.paths import get_path, create_dir
from src.utils.seed import set_seed
from src.utils.config import load_config

MUTATION_CATALOG = {
    "Deletion": ["Exon 45 Deletion", "Exon 51 Deletion", "Exon 44 Deletion",
                 "Exon 53 Deletion", "Exon 50 Deletion", "Exon 8 Deletion"],
    "Duplication": ["Duplication Exon 2", "Duplication Exon 3-7"],
    "Point Mutation": ["Point Mutation (Missense)"],
    "Nonsense Mutation": ["Nonsense Mutation (Premature Stop)"],
}

# CALIBRATED (Track A, 2026-09-06): computed from the verified ClinVar export,
# restricted to Pathogenic/Likely pathogenic variants only (n=3,680 of 12,032) --
# NOT the raw all-variant distribution, which is dominated by benign/VUS SNVs
# and gave a result contradicting known DMD epidemiology (caught and corrected
# during Track A). See docs/project_status.md for the full derivation.
CATEGORY_WEIGHTS = {"Deletion": 0.4766, "Duplication": 0.1863,
                     "Point Mutation": 0.1214, "Nonsense Mutation": 0.2157}

DYSTROPHIN_GENE_EXON_COUNT = 79

# CALIBRATED (Track A): real Yamamoto data (n=969) shows 43.9% of cases fall
# within exons 45-53 -- the real deletion hotspot region.
EXON_HOTSPOT_RANGE = (45, 53)
EXON_HOTSPOT_PROBABILITY = 0.439


def _sample_exon(rng: np.random.Generator) -> int:
    if rng.random() < EXON_HOTSPOT_PROBABILITY:
        return int(rng.integers(EXON_HOTSPOT_RANGE[0], EXON_HOTSPOT_RANGE[1] + 1))
    outside_choices = [e for e in range(1, DYSTROPHIN_GENE_EXON_COUNT + 1)
                        if not (EXON_HOTSPOT_RANGE[0] <= e <= EXON_HOTSPOT_RANGE[1])]
    return int(rng.choice(outside_choices))


def _simulate_clinical_and_genetic(num_patients: int, rng: np.random.Generator):
    records_clinical = []
    records_genetic = []
    categories = list(CATEGORY_WEIGHTS.keys())
    weights = list(CATEGORY_WEIGHTS.values())

    for i in range(num_patients):
        patient_id = f"P{i + 1:04d}"

        # CALIBRATED (Track A): real Yamamoto age 4-18 subset, mean=11.94, std=3.39
        # (near-symmetric, skew=0.003). ROUNDING FIX: int(round(...)) not int(...) --
        # int() truncation systematically biased age younger; verified fix closed
        # roughly half the resulting downstream CK gap.
        age = int(round(np.clip(rng.normal(11.94, 3.39), 4, 18)))

        functional_score = np.clip(34 - (age - 4) * 1.8 + rng.normal(0, 3), 0, 34)
        functional_score = round(float(functional_score), 1)

        ambulatory_prob = np.clip(functional_score / 34, 0.05, 0.95)
        ambulatory_status = int(rng.random() < ambulatory_prob)

        # CALIBRATED (Track A): log(CK) ~ Normal(10.142 - 0.1615*age, 0.6846),
        # fit via OLS on real Yamamoto age-vs-log(CK) (n=793, Pearson r=-0.647).
        # Clipping bounds [500,40000] cover both independent real cohorts
        # (Yamamoto min 39.5/max 28911; Under-2 min 1070/max 39124, used only
        # as an independent cross-check, never merged into this fit).
        log_ck_mean = 10.142 - 0.1615 * age
        ck_level = int(np.clip(np.exp(rng.normal(log_ck_mean, 0.6846)), 500, 40000))

        mri_score_placeholder = np.clip((34 - functional_score) / 34 * 4 + rng.normal(0, 0.3), 0, 4)
        mri_score_placeholder = round(float(mri_score_placeholder), 2)

        records_clinical.append({
            "patient_id": patient_id, "age": age, "ck_level": ck_level,
            "ambulatory_status": ambulatory_status,
            "mri_score_placeholder": mri_score_placeholder,
            "functional_score_placeholder": functional_score,
        })

        category = rng.choice(categories, p=weights)
        mutation_type = rng.choice(MUTATION_CATALOG[category])
        exon_information_placeholder = _sample_exon(rng)

        records_genetic.append({
            "patient_id": patient_id, "mutation_type": mutation_type,
            "mutation_category": category,
            "exon_information_placeholder": exon_information_placeholder,
            "_severity_for_image": round(1 - functional_score / 34, 3),
        })

    return pd.DataFrame(records_clinical), pd.DataFrame(records_genetic)


def _make_dummy_image(severity, size, save_path, rng):
    canvas_size = 128
    yy, xx = np.mgrid[0:canvas_size, 0:canvas_size]
    cx, cy = canvas_size / 2, canvas_size / 2
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    base = np.clip(1 - dist / (canvas_size / 2), 0, 1) ** 1.5
    noise = rng.normal(0, 0.08 + 0.1 * severity, size=(canvas_size, canvas_size))
    pattern = np.clip(base * (0.5 + 0.5 * severity) + noise, 0, 1)
    pixels = (pattern * 255).astype(np.uint8)
    img = Image.fromarray(pixels, mode="L").convert("RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, canvas_size - 30, canvas_size, canvas_size], fill=(0, 0, 0))
    draw.text((4, canvas_size - 27), "SIMULATED IMAGE", fill=(255, 255, 0))
    draw.text((4, canvas_size - 15), "NOT A REAL MRI", fill=(255, 255, 0))
    img.save(save_path)


def generate_dummy_dataset():
    config = load_config()
    set_seed(config["project"]["seed"])
    rng = np.random.default_rng(config["project"]["seed"])
    num_patients = config["data"]["num_dummy_patients"]

    clinical_df, genetic_df = _simulate_clinical_and_genetic(num_patients, rng)

    dummy_dir = get_path(config["data"]["dummy_dir"])
    create_dir(dummy_dir)
    clinical_path = os.path.join(dummy_dir, "clinical.csv")
    clinical_df.to_csv(clinical_path, index=False)
    genetic_path = os.path.join(dummy_dir, "genetic.csv")
    genetic_public_df = genetic_df.drop(columns=["_severity_for_image"])
    genetic_public_df.to_csv(genetic_path, index=False)

    images_dir = os.path.join(dummy_dir, "images")
    create_dir(images_dir)
    for _, row in genetic_df.iterrows():
        image_path = os.path.join(images_dir, f"{row['patient_id']}.png")
        _make_dummy_image(row["_severity_for_image"], config["data"]["image_size"], image_path, rng)

    print("Dummy multimodal dataset generated (SIMULATED DATA ONLY).\n")
    print(f"Clinical records: {len(clinical_df)}  -> {clinical_path}")
    print(f"Genetic records:  {len(genetic_public_df)}  -> {genetic_path}")
    print(f"Dummy images:     {len(genetic_df)}  -> {images_dir}\n")
    print("Mutation category counts (simulated, calibrated against real ClinVar data):")
    print(genetic_public_df["mutation_category"].value_counts().to_string())


if __name__ == "__main__":
    generate_dummy_dataset()
