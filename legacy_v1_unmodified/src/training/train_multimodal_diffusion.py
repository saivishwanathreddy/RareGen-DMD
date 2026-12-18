"""train_multimodal_diffusion.py — trains Model 5: RareGen-DMD Multimodal Diffusion
(diffusion trained on the Multimodal Fusion Baseline's shared latent space)."""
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
from src.data.dataset import MultimodalDMDDataset
from src.models.multimodal_model import MultimodalAutoencoder
from src.models.diffusion import LatentDiffusion


def load_trained_multimodal_model(config, device):
    model_path = get_path("models", "multimodal", "multimodal_autoencoder.pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Could not find {model_path}. Please run 'python src/training/train_multimodal.py' first.")
    checkpoint = torch.load(model_path, map_location=device)
    model_cfg = config["model"]
    model = MultimodalAutoencoder(
        clinical_dim=checkpoint["clinical_dim"], genetic_dim=checkpoint["genetic_dim"], image_size=checkpoint["image_size"],
        clinical_hidden_dim=model_cfg["clinical_hidden_dim"], genetic_hidden_dim=model_cfg["genetic_hidden_dim"],
        image_conv1_channels=model_cfg["image_conv1_channels"], image_conv2_channels=model_cfg["image_conv2_channels"],
        embedding_dim=model_cfg["clinical_embedding_dim"], fusion_hidden_dim=model_cfg["fusion_hidden_dim"],
        latent_dim=model_cfg["fusion_latent_dim"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def extract_shared_latents(multimodal_model, dataset, device):
    loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)
    with torch.no_grad():
        batch = next(iter(loader))
        shared_latents = multimodal_model.encode(batch["clinical"].to(device), batch["genetic"].to(device), batch["image"].to(device))
    return shared_latents.detach()


def train():
    config = load_config()
    set_seed(config["project"]["seed"])
    device = get_device(config["project"]["device"])

    multimodal_model = load_trained_multimodal_model(config, device)
    dataset = MultimodalDMDDataset()
    shared_latents = extract_shared_latents(multimodal_model, dataset, device)
    latent_dim = shared_latents.shape[1]

    latent_dataset = TensorDataset(shared_latents)
    dataloader = DataLoader(latent_dataset, batch_size=config["training"]["batch_size"], shuffle=True)

    diffusion_cfg = config["diffusion"]
    model = LatentDiffusion(latent_dim=latent_dim, timesteps=diffusion_cfg["timesteps"],
                             beta_start=diffusion_cfg["beta_start"], beta_end=diffusion_cfg["beta_end"],
                             time_embedding_dim=diffusion_cfg["time_embedding_dim"],
                             hidden_dim=diffusion_cfg["hidden_dim"]).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    epochs = config["training"]["epochs_diffusion"]
    loss_history = []

    print(f"Training RareGen-DMD Multimodal Diffusion (Model 5) on device: {device}")
    print(f"Shared latents extracted: {shared_latents.shape[0]} patients, latent_dim={latent_dim}\n")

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
    model_path = os.path.join(model_dir, "multimodal_diffusion.pth")
    torch.save({"state_dict": model.state_dict(), "latent_dim": latent_dim, "timesteps": diffusion_cfg["timesteps"],
                "beta_start": diffusion_cfg["beta_start"], "beta_end": diffusion_cfg["beta_end"],
                "time_embedding_dim": diffusion_cfg["time_embedding_dim"], "hidden_dim": diffusion_cfg["hidden_dim"]}, model_path)
    print(f"Model saved to: {model_path}")

    figures_dir = get_path("outputs", "figures")
    create_dir(figures_dir)
    plot_path = os.path.join(figures_dir, "multimodal_diffusion_loss.png")
    plt.figure(figsize=(8, 5))
    plt.plot(loss_history, color="crimson", linewidth=2)
    plt.title("RareGen-DMD Multimodal Diffusion (Model 5) Training Loss"); plt.xlabel("Epoch"); plt.ylabel("Noise-Prediction MSE")
    plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(plot_path); plt.close()
    print(f"Loss curve saved to: {plot_path}")
    return loss_history


if __name__ == "__main__":
    train()
