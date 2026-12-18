"""train_vae.py — trains Model 2: VAE."""
import os
import sys

import matplotlib.pyplot as plt
import torch
import torch.optim as optim

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.paths import get_path, create_dir
from src.utils.seed import set_seed
from src.utils.config import load_config, get_device
from src.models.vae import VAE, vae_loss_function
from src.training.train_autoencoder import load_combined_features


def train():
    config = load_config()
    set_seed(config["project"]["seed"])
    device = get_device(config["project"]["device"])

    features_df = load_combined_features()
    data_tensor = torch.tensor(features_df.values, dtype=torch.float32).to(device)
    input_dim = data_tensor.shape[1]

    model = VAE(input_dim=input_dim, hidden_dim=config["model"]["vae_hidden_dim"],
                latent_dim=config["model"]["vae_latent_dim"]).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    beta = config["training"]["kl_beta"]
    epochs = config["training"]["epochs_vae"]
    total_history, recon_history, kl_history = [], [], []

    print(f"Training VAE on device: {device}\nInput dim: {input_dim} | beta: {beta}\n")

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        reconstructed, mu, logvar = model(data_tensor)
        loss, recon_loss, kl_loss = vae_loss_function(reconstructed, data_tensor, mu, logvar, beta)
        loss.backward()
        optimizer.step()
        total_history.append(loss.item()); recon_history.append(recon_loss.item()); kl_history.append(kl_loss.item())
        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch [{epoch}/{epochs}]  Total: {loss.item():.4f}  Recon: {recon_loss.item():.4f}  KL: {kl_loss.item():.4f}")

    print(f"\nTraining complete! Final total loss: {total_history[-1]:.6f}")

    model_dir = get_path("models", "vae")
    create_dir(model_dir)
    model_path = os.path.join(model_dir, "vae.pth")
    torch.save({"state_dict": model.state_dict(), "input_dim": input_dim}, model_path)
    print(f"Model saved to: {model_path}")

    figures_dir = get_path("outputs", "figures")
    create_dir(figures_dir)
    plot_path = os.path.join(figures_dir, "vae_loss.png")
    plt.figure(figsize=(8, 5))
    plt.plot(total_history, label="Total Loss", color="royalblue", linewidth=2)
    plt.plot(recon_history, label="Reconstruction Loss", color="seagreen", linewidth=1.5, linestyle="--")
    plt.plot(kl_history, label="KL Divergence", color="indianred", linewidth=1.5, linestyle="--")
    plt.title("VAE Training Loss"); plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(plot_path); plt.close()
    print(f"Loss curve saved to: {plot_path}")
    return total_history, recon_history, kl_history


if __name__ == "__main__":
    train()
