"""multimodal_model.py — Model 3: Multimodal Fusion Baseline."""
import torch
import torch.nn as nn

from src.models.clinical_encoder import ClinicalEncoder, ClinicalDecoder
from src.models.genetic_encoder import GeneticEncoder, GeneticDecoder
from src.models.image_encoder import ImageEncoder, ImageDecoder
from src.models.fusion import FusionNetwork


class MultimodalAutoencoder(nn.Module):
    def __init__(self, clinical_dim: int, genetic_dim: int, image_size: int,
                 clinical_hidden_dim: int = 16, genetic_hidden_dim: int = 16,
                 image_conv1_channels: int = 8, image_conv2_channels: int = 16,
                 embedding_dim: int = 8, fusion_hidden_dim: int = 16, latent_dim: int = 8):
        super(MultimodalAutoencoder, self).__init__()
        self.clinical_encoder = ClinicalEncoder(clinical_dim, clinical_hidden_dim, embedding_dim)
        self.clinical_decoder = ClinicalDecoder(clinical_dim, clinical_hidden_dim, embedding_dim)
        self.genetic_encoder = GeneticEncoder(genetic_dim, genetic_hidden_dim, embedding_dim)
        self.genetic_decoder = GeneticDecoder(genetic_dim, genetic_hidden_dim, embedding_dim)
        self.image_encoder = ImageEncoder(image_size, 1, image_conv1_channels, image_conv2_channels, embedding_dim)
        self.image_decoder = ImageDecoder(image_size, 1, image_conv1_channels, image_conv2_channels, embedding_dim)
        self.fusion = FusionNetwork(embedding_dim, num_modalities=3, hidden_dim=fusion_hidden_dim, latent_dim=latent_dim)
        self.latent_dim = latent_dim

    def encode(self, clinical, genetic, image):
        c = self.clinical_encoder(clinical)
        g = self.genetic_encoder(genetic)
        i = self.image_encoder(image)
        return self.fusion.fuse(c, g, i)

    def decode(self, shared_latent):
        c, g, i = self.fusion.unfuse(shared_latent)
        return self.clinical_decoder(c), self.genetic_decoder(g), self.image_decoder(i)

    def forward(self, clinical, genetic, image):
        shared_latent = self.encode(clinical, genetic, image)
        c_recon, g_recon, i_recon = self.decode(shared_latent)
        return c_recon, g_recon, i_recon, shared_latent

    @torch.no_grad()
    def generate(self, num_samples: int):
        return self.decode(torch.randn(num_samples, self.latent_dim))


def multimodal_loss_function(clinical_recon, clinical_true, genetic_recon, genetic_true,
                              image_recon, image_true, clinical_weight=1.0, genetic_weight=1.0, image_weight=1.0):
    clinical_loss = nn.functional.mse_loss(clinical_recon, clinical_true)
    genetic_loss = nn.functional.mse_loss(genetic_recon, genetic_true)
    image_loss = nn.functional.mse_loss(image_recon, image_true)
    total = clinical_weight * clinical_loss + genetic_weight * genetic_loss + image_weight * image_loss
    return total, clinical_loss, genetic_loss, image_loss
