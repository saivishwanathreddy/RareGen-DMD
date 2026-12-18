"""model_comparison.py — Automated comparison across all 5 models using real evaluation results."""
import os
import sys
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.paths import get_path, create_dir
from src.evaluation.statistical import compare_statistics
from src.evaluation.fidelity import distribution_similarity, categorical_similarity
from src.evaluation.diversity import diversity_report
from src.evaluation.utility import downstream_utility_experiment
from src.evaluation.privacy import nearest_neighbor_similarity_check

NUMERIC_COLUMNS = ["age", "ck_level", "mri_score_placeholder", "functional_score_placeholder",
                    "ambulatory_status", "exon_information_placeholder"]
CATEGORICAL_COLUMN = "mutation_category"
UTILITY_TARGET = "ambulatory_status"
UTILITY_FEATURES = ["age", "ck_level", "mri_score_placeholder", "functional_score_placeholder"]


def load_real_reference_df():
    dummy_dir = get_path("data", "dummy")
    clinical = pd.read_csv(os.path.join(dummy_dir, "clinical.csv"))
    genetic = pd.read_csv(os.path.join(dummy_dir, "genetic.csv"))
    return clinical.merge(genetic[["patient_id", "mutation_category", "exon_information_placeholder"]], on="patient_id", how="inner")


def _evaluate_one_model(model_name, generate_fn, real_df, num_samples):
    try:
        synthetic_df = generate_fn(num_samples)
    except FileNotFoundError as e:
        return {"model": model_name, "status": "NOT TRAINED", "detail": str(e)}
    except Exception as e:
        return {"model": model_name, "status": "GENERATION FAILED", "detail": f"{type(e).__name__}: {e}"}
    if len(synthetic_df) == 0:
        return {"model": model_name, "status": "NO SAMPLES GENERATED"}

    stats_report = compare_statistics(real_df, synthetic_df, NUMERIC_COLUMNS)
    fidelity_report = distribution_similarity(real_df, synthetic_df, NUMERIC_COLUMNS)
    categorical_report = categorical_similarity(real_df, synthetic_df, CATEGORICAL_COLUMN)
    diversity = diversity_report(real_df, synthetic_df, NUMERIC_COLUMNS)
    utility = downstream_utility_experiment(real_df, synthetic_df, UTILITY_FEATURES, UTILITY_TARGET)
    _, privacy_summary = nearest_neighbor_similarity_check(real_df, synthetic_df, NUMERIC_COLUMNS)

    return {
        "model": model_name, "status": "Evaluated", "n_synthetic": len(synthetic_df),
        "avg_mean_abs_diff": round(stats_report["mean_abs_diff"].mean(), 4),
        "avg_ks_statistic": round(fidelity_report["ks_statistic"].mean(), 4),
        "avg_wasserstein_distance": round(fidelity_report["wasserstein_distance"].mean(), 4),
        "mutation_category_total_variation_distance": categorical_report.attrs["total_variation_distance"],
        "synthetic_mean_pairwise_distance": diversity["synthetic_pairwise_distances"].get("mean_pairwise_distance"),
        "synthetic_duplicate_rate": diversity["synthetic_duplicate_rate"],
        "utility_accuracy_trained_on_synthetic": utility["accuracy_trained_on_synthetic"],
        "utility_status": utility["status"],
        "privacy_flagged_fraction": privacy_summary["flagged_fraction"],
    }


def run_comparison(num_samples=10):
    from src.generation.generate_patient import (generate_baseline, generate_vae, generate_multimodal,
                                                    generate_latent_diffusion, generate_multimodal_diffusion)
    real_df = load_real_reference_df()
    model_runs = [("Baseline Autoencoder", generate_baseline), ("VAE", generate_vae),
                  ("Multimodal Fusion Baseline", generate_multimodal),
                  ("Latent Diffusion", generate_latent_diffusion),
                  ("RareGen-DMD Multimodal Diffusion", generate_multimodal_diffusion)]
    results = [_evaluate_one_model(name, fn, real_df, num_samples) for name, fn in model_runs]
    comparison_df = pd.DataFrame(results).set_index("model")
    report_path = get_path("outputs", "reports", "model_comparison.csv")
    create_dir(os.path.dirname(report_path))
    comparison_df.to_csv(report_path)
    print(comparison_df.to_string())
    print(f"\nSaved to: {report_path}")
    return comparison_df


if __name__ == "__main__":
    from src.utils.config import load_config
    config = load_config()
    run_comparison(num_samples=config["generation"]["num_synthetic_patients"])
