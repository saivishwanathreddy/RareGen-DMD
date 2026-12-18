"""fusion.py — multimodal fusion network."""
import torch
import torch.nn as nn


class FusionNetwork(nn.Module):
    def __init__(self, embedding_dim: int = 8, num_modalities: int = 3,
                 hidden_dim: int = 16, latent_dim: int = 8):
        super(FusionNetwork, self).__init__()
        self.embedding_dim = embedding_dim
        self.num_modalities = num_modalities
        self.concat_dim = embedding_dim * num_modalities
        self.latent_dim = latent_dim
        self.fuse_net = nn.Sequential(
            nn.Linear(self.concat_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, latent_dim),
        )
        self.unfuse_net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, self.concat_dim),
        )

    def fuse(self, clinical_embedding, genetic_embedding, image_embedding):
        concatenated = torch.cat([clinical_embedding, genetic_embedding, image_embedding], dim=1)
        return self.fuse_net(concatenated)

    def unfuse(self, shared_latent):
        concatenated = self.unfuse_net(shared_latent)
        c = concatenated[:, 0:self.embedding_dim]
        g = concatenated[:, self.embedding_dim:2 * self.embedding_dim]
        i = concatenated[:, 2 * self.embedding_dim:3 * self.embedding_dim]
        return c, g, i
