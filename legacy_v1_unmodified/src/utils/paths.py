"""paths.py — path helpers."""
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def get_path(*relative_parts) -> str:
    return os.path.join(PROJECT_ROOT, *relative_parts)

def create_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)

def ensure_parent_dir(file_path: str) -> None:
    create_dir(os.path.dirname(file_path))
