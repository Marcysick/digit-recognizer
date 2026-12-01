"""Общие утилиты: пути проекта, выбор устройства, воспроизводимость."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

# src/digit_recognizer/utils.py -> корень проекта на два уровня выше папки пакета
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "cnn.pt"


def get_device(prefer: str | None = None) -> torch.device:
    """Лучшее доступное устройство: Apple GPU (MPS) -> NVIDIA GPU (CUDA) -> CPU."""
    if prefer is not None:
        return torch.device(prefer)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    """Фиксирует все генераторы случайных чисел, чтобы результаты повторялись."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
