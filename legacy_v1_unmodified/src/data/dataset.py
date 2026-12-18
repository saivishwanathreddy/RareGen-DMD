"""dataset.py — PyTorch Dataset for the multimodal DMD data (unchanged from original build)."""
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.paths import get_path


class MultimodalDMDDataset(Dataset):
    def __init__(self, processed_dir: str = None):
        if processed_dir is None:
            processed_dir = get_path("data", "processed")
        clinical_df = pd.read_csv(os.path.join(processed_dir, "processed_clinical.csv"))
        genetic_df = pd.read_csv(os.path.join(processed_dir, "processed_genetic.csv"))
        images = np.load(os.path.join(processed_dir, "processed_images.npy"))
        genetic_df = genetic_df.reset_index(drop=True)
        image_lookup = {pid: images[i] for i, pid in enumerate(genetic_df["patient_id"])}
        merged_ids = sorted(set(clinical_df["patient_id"]) & set(genetic_df["patient_id"]))
        self.clinical_df = clinical_df.set_index("patient_id").loc[merged_ids]
        self.genetic_df = genetic_df.set_index("patient_id").loc[merged_ids]
        self.images = np.stack([image_lookup[pid] for pid in merged_ids], axis=0)
        self.patient_ids = merged_ids
        self.clinical_feature_names = list(self.clinical_df.columns)
        self.genetic_feature_names = list(self.genetic_df.columns)

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        patient_id = self.patient_ids[idx]
        clinical_vec = torch.tensor(self.clinical_df.iloc[idx].values, dtype=torch.float32)
        genetic_vec = torch.tensor(self.genetic_df.iloc[idx].values, dtype=torch.float32)
        image_tensor = torch.tensor(self.images[idx], dtype=torch.float32).unsqueeze(0)
        return {"clinical": clinical_vec, "genetic": genetic_vec, "image": image_tensor, "patient_id": patient_id}
