# RareGen-DMD
### A Multimodal Diffusion Framework for Synthetic Patient Generation in Duchenne Muscular Dystrophy

RareGen-DMD is a research framework for generating and evaluating synthetic tabular patient records inspired by Duchenne Muscular Dystrophy (DMD).

The project investigates autoencoder-based, variational, clinical-genetic fusion, and diffusion-based approaches for synthetic data generation. It evaluates data fidelity, utility, privacy-related risks, and the limitations of synthetic patient generation across multiple datasets.

**Project status:** Experimental research implementation with trained models, evaluation results, and comparative analysis.

---

## 1. Project Objectives

The main objectives of RareGen-DMD are:

- Develop synthetic tabular data generation approaches for DMD-related research.
- Investigate clinical and genetic feature representations.
- Explore latent diffusion for synthetic patient generation.
- Compare proposed models against established synthetic data generation baselines.
- Evaluate statistical fidelity, downstream utility, and privacy-related risks.
- Study the limitations of synthetic data when working with small and heterogeneous medical datasets.

## 2. Dataset Description

The project uses three datasets (D1, D2, and D3) for experimentation and evaluation. These are separate cohorts and are not treated as a single patient-level linked dataset.

### D1 – Primary DMD Dataset

- Contains 969 records.
- Used as the primary dataset for model development and evaluation.
- Includes clinical and genetic-related variables.
- Serves as the main experimental cohort.

### D2 – Systolic Subset

- Contains 162 records.
- Represents a subset of D1.
- Used for additional experiments and subgroup evaluation.
- Results from D1 and D2 are not interpreted as independent-cohort validation because of their overlap.

### D3 – Under-2 Dataset

- Contains 217 records in the frozen v2 experimental dataset.
- Represents a separate under-2 cohort.
- Used for additional evaluation and comparison.
- Maintained as a separate dataset rather than being merged with D1 or D2.

### ClinVar – Genetic Reference Dataset

ClinVar is used as a genetic reference source.

- Original reference records: 12,032.
- Pathogenic and likely pathogenic variants are used for variant-category analysis.
- The reference subset contains 3,680 variants.
- Used to examine genetic variant distributions and category proportions.

ClinVar is not linked to individual patient records in this project.

**Important:** D1, D2, D3, and ClinVar do not constitute a fully linked multimodal patient dataset. The project does not claim patient-level clinical-genetic linkage across these sources.

## 3. Proposed Models

The project investigates five model configurations.

| Model | Description |
|---|---|
| S1 | Autoencoder |
| S2 | Variational Autoencoder (VAE) |
| S3 | Clinical-Genetic Fusion |
| S4 | Latent Diffusion |
| S5 | RareGen-DMD – Proposed framework |

### S1 – Autoencoder

Learns compressed representations of tabular patient records and reconstructs the input features.

### S2 – Variational Autoencoder

Learns a probabilistic latent representation to support synthetic record generation.

### S3 – Clinical-Genetic Fusion

Explores the fusion of clinical and genetic feature representations within the available experimental data.

### S4 – Latent Diffusion

Investigates diffusion-based generation in a learned latent representation.

### S5 – RareGen-DMD

The proposed framework combining the investigated representation and generation approaches for DMD-related synthetic tabular data.

## 4. Baseline Models

The proposed framework is compared with established synthetic data generation methods:

- Gaussian Copula
- CTGAN
- TVAE

These baselines provide reference points for evaluating the proposed approaches.

## 5. Methodology

The overall experimental workflow consists of:

1. Dataset preparation and inspection.
2. Data preprocessing and feature handling.
3. Model training and synthetic record generation.
4. Synthetic data quality evaluation.
5. Statistical distribution comparison.
6. Downstream predictive utility evaluation.
7. Privacy-related evaluation.
8. Comparative analysis across models and datasets.

The evaluation considers:

- Statistical fidelity.
- Distribution similarity.
- Downstream predictive utility.
- Detection of exact duplicate records.
- Distance to closest real records.
- Membership inference attack performance.

## 6. Evaluation Metrics

The project uses multiple evaluation perspectives.

| Metric | Purpose |
|---|---|
| TVD | Measures differences between categorical distributions. |
| TSTR | Evaluates models trained on synthetic data and tested on real data. |
| R² | Measures predictive performance. |
| DCR | Distance to Closest Record; examines similarity to real records. |
| Exact Copy Rate | Measures exact synthetic-record duplication. |
| MIA AUC | Evaluates membership inference attack performance. |

No single metric is sufficient to establish that synthetic medical records are clinically valid or privacy-preserving.

## 7. Experimental Results

The following values are reported in the existing experimental evaluation artifacts.

### 7.1 Statistical Fidelity

For the reported S5 comparison:

- S5 TVD: 0.085
- TVAE TVD: 0.087

The results indicate a slightly lower TVD for S5 in this comparison.

### 7.2 Downstream Utility

For the D1 log(CK) prediction experiment:

- S5 TSTR R²: 0.495
- Real-on-real R²: 0.562

This indicates that synthetic-data predictive performance remains below the real-data reference in this experiment.

### 7.3 Privacy-Related Evaluation

Reported S5 membership inference AUC:

- D1: 0.545
- D2: 0.572

The reported DCR ratio is 1.08.

These metrics provide limited empirical evidence about privacy-related risks. They do not establish formal privacy guarantees.

### 7.4 Exact Record Duplication

The reported exact-copy rates across evaluated configurations range from approximately 0.5% to 6.1% for D3.

These results are considered when assessing synthetic record memorization and duplication.

### 7.5 Dataset-Specific Limitations

Some datasets exhibit limited feature variability.

In particular:

- D1 contains configurations where certain genetic/event variables are constant.
- D2 also exhibits limited variability in some evaluated variables.
- D3 is retained as a separate evaluation cohort.
- Results must be interpreted in the context of dataset size, feature distributions, and cohort overlap.

The experimental results should not be interpreted as evidence of clinical validation.

## 8. Repository Structure

The repository contains the following major components:

```text
RareGen-DMD/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── restricted/
│
├── models/
│   ├── D1/
│   ├── D2/
│   └── D3/
│
├── raregen/
│
├── evaluation/
│   ├── key_metrics_final.csv
│   ├── final_model_results.csv
│   └── paired_contrasts.csv
│
├── Final results/
│   ├── D1/
│   ├── D2/
│   ├── D3/
│   └── RareGen-DMD_Final_Results_Report.md
│
├── scripts/
│
├── requirements-v2.txt
├── RUN_ON_WINDOWS.md
└── README.md
```

The directory listing represents the major project components; individual files may vary across repository versions.

## 9. Technology Stack

- Python 3.11
- PyTorch
- TensorFlow
- NumPy
- Pandas
- Scikit-learn
- SDV
- Matplotlib
- Seaborn

### Development Environment

The experiments were developed using a Windows environment with GPU acceleration.

Hardware used:

- NVIDIA GeForce RTX 3050 (6 GB VRAM)
- 32 GB DDR5 RAM
- Intel Core i7 13th Generation HX processor

## 10. Installation

Clone the repository:

```bash
git clone https://github.com/SkFasi783/RareGen-DMD.git
```

Navigate to the project directory:

```bash
cd RareGen-DMD
```

Create a virtual environment using Python 3.11:

```bash
py -3.11 -m venv .venv
```

Activate the environment in PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install dependencies:

```bash
pip install -r requirements-v2.txt
```

For additional Windows-specific setup and execution instructions, refer to `RUN_ON_WINDOWS.md`.

## 11. Reproducibility

The project maintains experimental artifacts, including:

- Model checkpoints.
- Dataset-specific model outputs.
- Evaluation CSV files.
- Frozen data splits.
- Comparative evaluation results.
- Result visualizations.
- Final experimental report.

The presence of a checkpoint does not independently establish that a particular experiment has been successfully reproduced. Reproduction requires the corresponding configuration, data split, preprocessing steps, and evaluation procedure.

## 12. Research Limitations

RareGen-DMD is an experimental research project.

Important limitations include:

1. The available datasets are relatively small and heterogeneous.
2. D1 and D2 overlap and cannot be treated as independent validation cohorts.
3. D3 is evaluated separately.
4. ClinVar is used as a genetic reference and is not patient-level linked.
5. Limited feature variability can affect model training and evaluation.
6. Synthetic records are not verified clinical observations.
7. Privacy-related evaluation metrics do not provide formal privacy guarantees.
8. The framework has not been clinically validated.

The project is intended for research and educational purposes, not clinical diagnosis, treatment, or medical decision-making.

## 13. Future Work

Potential future research directions include:

- Improving synthetic data generation for small medical datasets.
- Investigating more robust clinical-genetic representation learning.
- Improving privacy evaluation.
- Exploring additional diffusion architectures.
- Evaluating generalization across independent datasets.
- Investigating clinically meaningful validation strategies.

## 14. Acknowledgements and Data Sources

The project uses publicly available research data and genetic reference information.

- DMD clinical research datasets: Yamamoto/Dryad source data.
- Genetic reference information: ClinVar.

Original dataset publications and access conditions should be consulted before reuse or redistribution.

## 15. Author

**Shaik Fasi Ur Rahaman**

B.Tech – Computer Science and Engineering (Data Science)

CMR Technical Campus

GitHub: [SkFasi783](https://github.com/SkFasi783)

**Nalla Sai Vishwanath Reddy**

B.Tech – Computer Science and Engineering (Data Science)

CMR Technical Campus


**Peddaboina Poojitha**

B.Tech – Computer Science and Engineering (Data Science)

CMR Technical Campus

**Kodipaka Vivek Raju**

B.Tech – Computer Science and Engineering (Data Science)

CMR Technical Campus

## 16. Disclaimer

RareGen-DMD is an academic research prototype.

It does not generate real patient records, establish clinical validity, or guarantee privacy. All generated records are synthetic and must not be used for diagnosis, treatment, or clinical decision-making.

---

**RareGen-DMD – Research on Synthetic Patient Generation for Duchenne Muscular Dystrophy.**
