"""diffusion.py — Model 4/5 backbone: real DDPM-style latent diffusion.
Reverse-sampling formula's algebraic correctness against the true posterior mean,
and the beta_end=0.1 schedule calibration, were both verified during original build
(see docs/methodology.md) -- unchanged here, math not touched during reconstruction."""
import math
import torch
import torch.nn as nn


def linear_beta_schedule(timesteps: int, beta_start: float = 0.0001, beta_end: float = 0.02) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, timesteps)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, embedding_dim: int):
        super(SinusoidalTimeEmbedding, self).__init__()
        self.embedding_dim = embedding_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.embedding_dim // 2
        freq_exponents = torch.arange(half_dim, device=t.device).float() / max(half_dim - 1, 1)
        inv_freq = torch.exp(-math.log(10000) * freq_exponents)
        angles = t.float().unsqueeze(1) * inv_freq.unsqueeze(0)
        embedding = torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
        if embedding.shape[1] < self.embedding_dim:
            embedding = nn.functional.pad(embedding, (0, self.embedding_dim - embedding.shape[1]))
        return embedding


class NoisePredictor(nn.Module):
    def __init__(self, latent_dim: int, time_embedding_dim: int = 16, hidden_dim: int = 32):
        super(NoisePredictor, self).__init__()
        self.time_embedding = SinusoidalTimeEmbedding(time_embedding_dim)
        self.net = nn.Sequential(
            nn.Linear(latent_dim + time_embedding_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = self.time_embedding(t)
        return self.net(torch.cat([x_t, t_emb], dim=1))


class LatentDiffusion(nn.Module):
    def __init__(self, latent_dim: int, timesteps: int = 100,
                 beta_start: float = 0.0001, beta_end: float = 0.1,
                 time_embedding_dim: int = 16, hidden_dim: int = 32):
        super(LatentDiffusion, self).__init__()
        self.latent_dim = latent_dim
        self.timesteps = timesteps
        betas = linear_beta_schedule(timesteps, beta_start, beta_end)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)
        alpha_bars_prev = torch.cat([torch.tensor([1.0]), alpha_bars[:-1]])
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("alpha_bars_prev", alpha_bars_prev)
        self.noise_predictor = NoisePredictor(latent_dim, time_embedding_dim, hidden_dim)

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_ab = self.alpha_bars[t].sqrt().unsqueeze(1)
        sqrt_1mab = (1.0 - self.alpha_bars[t]).sqrt().unsqueeze(1)
        return sqrt_ab * x0 + sqrt_1mab * noise, noise

    def training_loss(self, x0):
        batch_size = x0.shape[0]
        t = torch.randint(0, self.timesteps, (batch_size,), device=x0.device).long()
        x_t, true_noise = self.q_sample(x0, t)
        predicted_noise = self.noise_predictor(x_t, t)
        return nn.functional.mse_loss(predicted_noise, true_noise)

    @torch.no_grad()
    def p_sample(self, x_t, t: int):
        batch_size = x_t.shape[0]
        t_batch = torch.full((batch_size,), t, device=x_t.device, dtype=torch.long)
        predicted_noise = self.noise_predictor(x_t, t_batch)
        beta_t, alpha_t, alpha_bar_t = self.betas[t], self.alphas[t], self.alpha_bars[t]
        mean = (1.0 / alpha_t.sqrt()) * (x_t - (beta_t / (1.0 - alpha_bar_t).sqrt()) * predicted_noise)
        if t > 0:
            return mean + beta_t.sqrt() * torch.randn_like(x_t)
        return mean

    @torch.no_grad()
    def sample(self, num_samples: int, device=None):
        if device is None:
            device = self.betas.device
        x_t = torch.randn(num_samples, self.latent_dim, device=device)
        for t in reversed(range(self.timesteps)):
            x_t = self.p_sample(x_t, t)
        return x_t
