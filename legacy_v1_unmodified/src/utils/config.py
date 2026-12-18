"""config.py — config loader."""
import yaml
from src.utils.paths import get_path

def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = get_path("config.yaml")
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def get_device(preferred: str = "auto"):
    import torch
    if preferred == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if preferred == "cuda":
        print("Warning: CUDA was requested but no GPU is available. Using CPU instead.")
    return torch.device("cpu")
