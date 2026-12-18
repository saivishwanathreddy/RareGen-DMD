"""clinical_encoder.py — clinical modality encoder/decoder."""
import torch.nn as nn


class ClinicalEncoder(nn.Module):
    def __init__(self, clinical_dim: int, hidden_dim: int = 16, embedding_dim: int = 8):
        super(ClinicalEncoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(clinical_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, clinical_features):
        return self.net(clinical_features)


class ClinicalDecoder(nn.Module):
    def __init__(self, clinical_dim: int, hidden_dim: int = 16, embedding_dim: int = 8):
        super(ClinicalDecoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, clinical_dim),
        )

    def forward(self, embedding):
        return self.net(embedding)
