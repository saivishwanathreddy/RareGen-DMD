"""train_multimodal.py — trains Model 3: Multimodal Fusion Baseline."""
import os
import sys

import matplotlib.pyplot as plt
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.utils.paths import get_path, create_dir
from src.utils.seed import set_seed
from src.utils.config import load_config, get_device
from src.data.dataset import MultimodalDMDDataset
from src.models.multimodal_model import MultimodalAutoencoder, multimodal_loss_function


def train():
    config = load_config()
    set_seed(config["project"]["seed"])
    device = get_device(config["project"]["device"])

    dataset = MultimodalDMDDataset()
    dataloader = DataLoader(dataset, batch_size=config["training"]["batch_size"], shuffle=True)
    clinical_dim = len(dataset.clinical_feature_names)
    genetic_dim = len(dataset.genetic_feature_names)
    image_size = config["data"]["image_size"]
    model_cfg = config["model"]

    model = MultimodalAutoencoder(
        clinical_dim=clinical_dim, genetic_dim=genetic_dim, image_size=image_size,
        clinical_hidden_dim=model_cfg["clinical_hidden_dim"], genetic_hidden_dim=model_cfg["genetic_hidden_dim"],
        image_conv1_channels=model_cfg["image_conv1_channels"], image_conv2_channels=model_cfg["image_conv2_channels"],
        embedding_dim=model_cfg["clinical_embedding_dim"], fusion_hidden_dim=model_cfg["fusion_hidden_dim"],
        latent_dim=model_cfg["fusion_latent_dim"],
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    epochs = config["training"]["epochs_multimodal"]
    history = {"total": [], "clinical": [], "genetic": [], "image": []}

    print(f"Training Multimodal Fusion Baseline on device: {device}")
    print(f"clinical_dim={clinical_dim}  genetic_dim={genetic_dim}  image_size={image_size}\n")

    for epoch in range(1, epochs + 1):
        epoch_totals = {"total": 0.0, "clinical": 0.0, "genetic": 0.0, "image": 0.0}
        num_batches = 0
        for batch in dataloader:
            clinical = batch["clinical"].to(device)
            genetic = batch["genetic"].to(device)
            image = batch["image"].to(device)
            optimizer.zero_grad()
            c_recon, g_recon, i_recon, _ = model(clinical, genetic, image)
            total_loss, c_loss, g_loss, i_loss = multimodal_loss_function(c_recon, clinical, g_recon, genetic, i_recon, image)
            total_loss.backward()
            optimizer.step()
            epoch_totals["total"] += total_loss.item(); epoch_totals["clinical"] += c_loss.item()
            epoch_totals["genetic"] += g_loss.item(); epoch_totals["image"] += i_loss.item()
            num_batches += 1
        for key in epoch_totals:
            history[key].append(epoch_totals[key] / num_batches)
        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch [{epoch}/{epochs}]  Total: {history['total'][-1]:.4f}  "
                  f"Clinical: {history['clinical'][-1]:.4f}  Genetic: {history['genetic'][-1]:.4f}  Image: {history['image'][-1]:.4f}")

    print(f"\nTraining complete! Final total loss: {history['total'][-1]:.6f}")

    model_dir = get_path("models", "multimodal")
    create_dir(model_dir)
    model_path = os.path.join(model_dir, "multimodal_autoencoder.pth")
    torch.save({"state_dict": model.state_dict(), "clinical_dim": clinical_dim,
                "genetic_dim": genetic_dim, "image_size": image_size}, model_path)
    print(f"Model saved to: {model_path}")

    figures_dir = get_path("outputs", "figures")
    create_dir(figures_dir)
    plot_path = os.path.join(figures_dir, "multimodal_loss.png")
    plt.figure(figsize=(8, 5))
    plt.plot(history["total"], label="Total Loss", color="royalblue", linewidth=2)
    plt.plot(history["clinical"], label="Clinical Loss", linestyle="--", linewidth=1.3)
    plt.plot(history["genetic"], label="Genetic Loss", linestyle="--", linewidth=1.3)
    plt.plot(history["image"], label="Image Loss", linestyle="--", linewidth=1.3)
    plt.title("Multimodal Fusion Baseline Training Loss"); plt.xlabel("Epoch"); plt.ylabel("MSE Loss")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(plot_path); plt.close()
    print(f"Loss curve saved to: {plot_path}")
    return history


if __name__ == "__main__":
    train()
