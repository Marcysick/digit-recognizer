"""Загрузка MNIST и подготовка данных.

MNIST: 70 000 ч/б картинок рукописных цифр 28x28 (60 000 train + 10 000 test).
Пиксели — uint8 от 0 (фон, чёрный) до 255 (чернила, белый).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .utils import DATA_DIR

# Среднее и стандартное отклонение яркости пикселей train-части MNIST (в шкале [0, 1]).
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def load_mnist(train: bool = True, data_dir: Path | str = DATA_DIR) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает (images, labels) как NumPy-массивы.

    images: (N, 28, 28) uint8, labels: (N,) int64.
    При первом вызове скачивает датасет (~12 МБ) в `data_dir`.
    """
    from torchvision.datasets import MNIST  # импорт здесь, чтобы модуль грузился быстро

    ds = MNIST(root=str(data_dir), train=train, download=True)
    return ds.data.numpy(), ds.targets.numpy().astype(np.int64)


def train_val_split(
    x: np.ndarray, y: np.ndarray, val_size: int = 5000, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Случайно отделяет `val_size` примеров под валидацию.

    Картинки и метки перемешиваются ОДНОЙ и той же перестановкой, иначе связь
    «картинка <-> ответ» разрушится.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x))
    val_idx, train_idx = perm[:val_size], perm[val_size:]
    return x[train_idx], y[train_idx], x[val_idx], y[val_idx]


def to_tensor(images_uint8: np.ndarray | torch.Tensor) -> torch.Tensor:
    """(N, 28, 28) uint8 -> (N, 1, 28, 28) float32 в диапазоне [0, 1].

    Ось 1 — каналы: PyTorch ждёт картинки в формате (N, C, H, W).
    """
    t = torch.as_tensor(images_uint8)
    return t.float().div_(255.0).unsqueeze(1)
