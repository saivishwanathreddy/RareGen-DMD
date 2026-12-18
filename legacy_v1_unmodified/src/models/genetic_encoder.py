"""genetic_encoder.py — genetic modality encoder/decoder. Operates on ALREADY
one-hot-encoded genetic features -- see src/data/preprocess.py."""
import torch.nn as nn


class GeneticEncoder(nn.Module):
    def __init__(self, genetic_dim: int, hidden_dim: int = 16, embedding_dim: int = 8):
        super(GeneticEncoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(genetic_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, genetic_features):
        return self.net(genetic_features)


class GeneticDecoder(nn.Module):
    def __init__(self, genetic_dim: int, hidden_dim: int = 16, embedding_dim: int = 8):
        super(GeneticDecoder, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, genetic_dim),
        )

    def forward(self, embedding):
        return self.net(embedding)
