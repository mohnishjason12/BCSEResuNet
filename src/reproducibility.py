"""
Reproducibility and Determinism Utilities
Ensures strict reproducibility across Python, NumPy, PyTorch CPU, and PyTorch CUDA.
"""

import os
import random
import platform
import numpy as np
import torch


def seed_everything(seed: int = 42) -> None:
    """Set global seeds for Python, NumPy, and PyTorch CPU/CUDA."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Worker initialization function for PyTorch DataLoader to ensure deterministic batches."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_generator(seed: int = 42) -> torch.Generator:
    """Return a seeded PyTorch Generator for DataLoaders."""
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def get_environment_info() -> dict:
    """Extract full hardware and software environment details for reproducibility audit."""
    info = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_model": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None (CPU/MPS)"
        ),
        "vram_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            if torch.cuda.is_available()
            else 0.0
        ),
        "cuda_version": (
            torch.version.cuda if (hasattr(torch.version, "cuda") and torch.version.cuda) else "N/A"
        ),
        "cudnn_version": (
            torch.backends.cudnn.version() if torch.cuda.is_available() else "N/A"
        ),
    }
    return info
