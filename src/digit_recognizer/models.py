"""Модели на PyTorch.

Все модели принимают тензор (N, 1, 28, 28) float32 со значениями в [0, 1]
(0 — фон, 1 — чернила, как в MNIST) и возвращают логиты (N, 10).
Нормализация (x - mean) / std делается внутри модели, поэтому снаружи о ней
думать не нужно ни при обучении, ни при распознавании фото.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .data import MNIST_MEAN, MNIST_STD


class Normalize(nn.Module):
    def __init__(self, mean: float = MNIST_MEAN, std: float = MNIST_STD):
        super().__init__()
        self.mean, self.std = mean, std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class MLP(nn.Module):
    """Полносвязная сеть: картинка разворачивается в вектор из 784 чисел."""

    def __init__(self, hidden: int = 128, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            Normalize(),
            nn.Flatten(),                 # (N,1,28,28) -> (N,784)
            nn.Linear(28 * 28, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    """Два свёрточных слоя 3x3 + BatchNorm + ReLU, затем MaxPool, уменьшающий картинку в 2 раза."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class DigitCNN(nn.Module):
    """Свёрточная сеть — финальная модель проекта.

    (N,1,28,28) -> block(32) -> (N,32,14,14) -> block(64) -> (N,64,7,7)
    -> flatten 3136 -> Linear 128 -> Linear 10
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            Normalize(),
            conv_block(1, 32),
            conv_block(32, 64),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


ARCHITECTURES = {"MLP": MLP, "DigitCNN": DigitCNN}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_model(model: nn.Module, path: Path | str, meta: dict | None = None) -> None:
    """Сохраняет веса + имя архитектуры + метаданные (точность, параметры обучения)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"arch": type(model).__name__, "state_dict": state, "meta": meta or {}}, path)


def load_model(path: Path | str, device: torch.device | str = "cpu") -> tuple[nn.Module, dict]:
    """Загружает модель, сохранённую save_model. Возвращает (model в режиме eval, meta)."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = ARCHITECTURES[ckpt["arch"]]()
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt.get("meta", {})
