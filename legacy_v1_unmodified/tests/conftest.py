"""conftest.py — shared pytest fixtures. Tests never require real DMD data
(Track A tests); Track B tests are separate and require real data files."""
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import torch  # noqa: F401
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

import pytest
from src.data.dummy_data import generate_dummy_dataset
from src.data.preprocess import preprocess


@pytest.fixture(scope="session", autouse=True)
def ensure_dummy_data_and_processed():
    generate_dummy_dataset()
    preprocess()
