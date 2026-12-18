"""vae.py — Model 2: Variational Autoencoder."""
import torch
import torch.nn as nn


class VAE(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 16, latent_dim: int = 4):
        super(VAE, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.encoder_trunk = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x):
        h = self.encoder_trunk(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        sigma = torch.exp(0.5 * logvar)
        return mu + sigma * torch.randn_like(sigma)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

    @torch.no_grad()
    def generate(self, num_samples: int):
        return self.decode(torch.randn(num_samples, self.latent_dim))


def vae_loss_function(reconstructed, original, mu, logvar, beta: float = 0.5):
    reconstruction_loss = nn.functional.mse_loss(reconstructed, original, reduction="mean")
    kl_loss = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
    return reconstruction_loss + beta * kl_loss, reconstruction_loss, kl_loss
