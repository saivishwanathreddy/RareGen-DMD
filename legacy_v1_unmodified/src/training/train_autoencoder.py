"""train_autoencoder.py — trains Model 1: Baseline Autoencoder."""
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.optim as optim

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.paths import get_path, create_dir
from src.utils.seed import set_seed
from src.utils.config import load_config, get_device
from src.models.autoencoder import Autoencoder


def load_combined_features() -> pd.DataFrame:
    path = get_path("data", "processed", "processed_combined.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Could not find {path}. Please run 'python src/data/preprocess.py' first.")
    return pd.read_csv(path).drop(columns=["patient_id"])


def train():
    config = load_config()
    set_seed(config["project"]["seed"])
    device = get_device(config["project"]["device"])

    features_df = load_combined_features()
    data_tensor = torch.tensor(features_df.values, dtype=torch.float32).to(device)
    input_dim = data_tensor.shape[1]

    model = Autoencoder(input_dim=input_dim, hidden_dim=config["model"]["baseline_hidden_dim"],
                         latent_dim=config["model"]["baseline_latent_dim"]).to(device)
    criterion = torch.nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    epochs = config["training"]["epochs_baseline"]
    loss_history = []

    print(f"Training Baseline Autoencoder on device: {device}")
    print(f"Input dim: {input_dim}\n")

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        reconstructed = model(data_tensor)
        loss = criterion(reconstructed, data_tensor)
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())
        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch [{epoch}/{epochs}]  Loss: {loss.item():.6f}")

    print(f"\nTraining complete! Final loss: {loss_history[-1]:.6f}")

    model_dir = get_path("models", "baseline")
    create_dir(model_dir)
    model_path = os.path.join(model_dir, "autoencoder.pth")
    torch.save({"state_dict": model.state_dict(), "input_dim": input_dim}, model_path)
    print(f"Model saved to: {model_path}")

    figures_dir = get_path("outputs", "figures")
    create_dir(figures_dir)
    plot_path = os.path.join(figures_dir, "baseline_loss.png")
    plt.figure(figsize=(8, 5))
    plt.plot(loss_history, color="royalblue", linewidth=2)
    plt.title("Baseline Autoencoder Training Loss")
    plt.xlabel("Epoch"); plt.ylabel("MSE Loss"); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(plot_path); plt.close()
    print(f"Loss curve saved to: {plot_path}")
    return loss_history


if __name__ == "__main__":
    train()
