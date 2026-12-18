"""cg_autoencoder.py -- Stage 3: clinical + genetic fusion autoencoder (adapted from legacy multimodal_model.py: image branch removed)."""
import torch
import torch.nn as nn
from raregen.models.clinical_encoder import ClinicalEncoder, ClinicalDecoder
from raregen.models.genetic_encoder import GeneticEncoder, GeneticDecoder
from raregen.models.fusion2 import FusionNetwork


class ClinicalGeneticAutoencoder(nn.Module):
    def __init__(self, clinical_dim, genetic_dim, hidden_dim=128, embedding_dim=16, fusion_hidden_dim=64, latent_dim=16):
        super().__init__()
        self.clinical_encoder = ClinicalEncoder(clinical_dim, hidden_dim, embedding_dim)
        self.clinical_decoder = ClinicalDecoder(clinical_dim, hidden_dim, embedding_dim)
        self.genetic_encoder = GeneticEncoder(genetic_dim, hidden_dim, embedding_dim)
        self.genetic_decoder = GeneticDecoder(genetic_dim, hidden_dim, embedding_dim)
        self.fusion = FusionNetwork(embedding_dim, 2, fusion_hidden_dim, latent_dim)
        self.latent_dim = latent_dim

    def encode(self, clinical, genetic):
        return self.fusion.fuse(self.clinical_encoder(clinical), self.genetic_encoder(genetic))

    def decode(self, z):
        c, g = self.fusion.unfuse(z)
        return self.clinical_decoder(c), self.genetic_decoder(g)

    def forward(self, clinical, genetic):
        z = self.encode(clinical, genetic)
        c, g = self.decode(z)
        return c, g, z

    @torch.no_grad()
    def generate(self, num_samples):
        return self.decode(torch.randn(num_samples, self.latent_dim))
