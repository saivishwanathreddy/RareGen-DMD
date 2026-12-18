"""fusion2.py -- N-modality fusion network (clinical + genetic). Adapted from legacy fusion.py: the hard-coded 3-modality
signature (clinical, genetic, image) is replaced by a generic one; the layer structure (concat -> MLP -> shared latent, and back) is unchanged."""
import torch
import torch.nn as nn


class FusionNetwork(nn.Module):
    def __init__(self, embedding_dim: int = 16, num_modalities: int = 2, hidden_dim: int = 64, latent_dim: int = 16):
        super().__init__()
        self.embedding_dim, self.num_modalities, self.latent_dim = embedding_dim, num_modalities, latent_dim
        self.concat_dim = embedding_dim * num_modalities
        self.fuse_net = nn.Sequential(nn.Linear(self.concat_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, latent_dim))
        self.unfuse_net = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, self.concat_dim))

    def fuse(self, *embeddings):
        assert len(embeddings) == self.num_modalities
        return self.fuse_net(torch.cat(embeddings, dim=1))

    def unfuse(self, shared_latent):
        cat = self.unfuse_net(shared_latent)
        return [cat[:, i * self.embedding_dim:(i + 1) * self.embedding_dim] for i in range(self.num_modalities)]
