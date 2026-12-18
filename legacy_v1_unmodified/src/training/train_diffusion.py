"""train_diffusion.py — trains Model 4: Latent Diffusion (on the VAE's latent space)."""
import os
import sys

import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.paths import get_path, create_dir
from src.utils.seed import set_seed
from src.utils.config import load_config, get_device
from src.models.vae import VAE
from src.models.diffusion import LatentDiffusion
from src.training.train_autoencoder import load_combined_features


def load_trained_vae(config, device):
    vae_path = get_path("models", "vae", "vae.pth")
    if not os.path.exists(vae_path):
        raise FileNotFoundError(f"Could not find {vae_path}. Please run 'python src/training/train_vae.py' first.")
    checkpoint = torch.load(vae_path, map_location=device)
    vae = VAE(input_dim=checkpoint["input_dim"], hidden_dim=config["model"]["vae_hidden_dim"],
              latent_dim=config["model"]["vae_latent_dim"]).to(device)
    vae.load_state_dict(checkpoint["state_dict"])
    vae.eval()
    return vae


def train():
    config = load_config()
    set_seed(config["project"]["seed"])
    device = get_device(config["project"]["device"])

    vae = load_trained_vae(config, device)
    features_df = load_combined_features()
    data_tensor = torch.tensor(features_df.values, dtype=torch.float32).to(device)
    with torch.no_grad():
        mu, _ = vae.encode(data_tensor)
    latents = mu.detach()
    latent_dim = latents.shape[1]

    dataset = TensorDataset(latents)
    dataloader = DataLoader(dataset, batch_size=config["training"]["batch_size"], shuffle=True)

    diffusion_cfg = config["diffusion"]
    model = LatentDiffusion(latent_dim=latent_dim, timesteps=diffusion_cfg["timesteps"],
                             beta_start=diffusion_cfg["beta_start"], beta_end=diffusion_cfg["beta_end"],
                             time_embedding_dim=diffusion_cfg["time_embedding_dim"],
                             hidden_dim=diffusion_cfg["hidden_dim"]).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    epochs = config["training"]["epochs_diffusion"]
    loss_history = []

    print(f"Training Latent Diffusion (Model 4) on device: {device}")
    print(f"Latents extracted from VAE: {latents.shape[0]} patients, latent_dim={latent_dim}\n")

    for epoch in range(1, epochs + 1):
        epoch_loss, num_batches = 0.0, 0
        for (batch_latents,) in dataloader:
            optimizer.zero_grad()
            loss = model.training_loss(batch_latents)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item(); num_batches += 1
        avg_loss = epoch_loss / num_batches
        loss_history.append(avg_loss)
        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch [{epoch}/{epochs}]  Noise-prediction MSE: {avg_loss:.6f}")

    print(f"\nTraining complete! Final noise-prediction MSE: {loss_history[-1]:.6f}")

    model_dir = get_path("models", "diffusion")
    create_dir(model_dir)
    model_path = os.path.join(model_dir, "latent_diffusion.pth")
    torch.save({"state_dict": model.state_dict(), "latent_dim": latent_dim, "timesteps": diffusion_cfg["timesteps"],
                "beta_start": diffusion_cfg["beta_start"], "beta_end": diffusion_cfg["beta_end"],
                "time_embedding_dim": diffusion_cfg["time_embedding_dim"], "hidden_dim": diffusion_cfg["hidden_dim"]}, model_path)
    print(f"Model saved to: {model_path}")

    figures_dir = get_path("outputs", "figures")
    create_dir(figures_dir)
    plot_path = os.path.join(figures_dir, "diffusion_loss.png")
    plt.figure(figsize=(8, 5))
    plt.plot(loss_history, color="darkorange", linewidth=2)
    plt.title("Latent Diffusion (Model 4) Training Loss"); plt.xlabel("Epoch"); plt.ylabel("Noise-Prediction MSE")
    plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(plot_path); plt.close()
    print(f"Loss curve saved to: {plot_path}")
    return loss_history


if __name__ == "__main__":
    train()
