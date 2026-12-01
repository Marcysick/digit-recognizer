"""Аугментация данных прямо на GPU, сразу для целой пачки.

Идея: во время обучения каждую картинку случайно немного искажаем (поворот,
сдвиг, масштаб, наклон, толщина линий). Модель видит «новые» примеры каждую
эпоху и учится не зависеть от этих мелочей. Это сильно помогает на реальных
фото, где цифры никогда не бывают такими аккуратными, как в MNIST.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def random_affine(
    x: torch.Tensor,
    max_rotate: float = 12.0,
    max_shear: float = 10.0,
    scale: tuple[float, float] = (0.85, 1.15),
    max_shift: float = 0.12,
) -> torch.Tensor:
    """Случайное аффинное преобразование для каждой картинки пачки (N, C, H, W).

    max_rotate, max_shear — в градусах; max_shift — доля размера картинки.
    """
    n, dev = x.shape[0], x.device

    def uniform(lo, hi):
        return torch.rand(n, device=dev) * (hi - lo) + lo

    angle = uniform(-max_rotate, max_rotate) * math.pi / 180
    shear = uniform(-max_shear, max_shear) * math.pi / 180
    s = uniform(*scale)
    # Координаты в affine_grid нормированы в [-1, 1], поэтому доля сдвига умножается на 2
    tx = uniform(-max_shift, max_shift) * 2
    ty = uniform(-max_shift, max_shift) * 2

    cos, sin, tan = torch.cos(angle), torch.sin(angle), torch.tan(shear)
    # Прямое преобразование M = Rotation @ Shear @ Scale (матрицы 2x2 для каждой картинки)
    m = torch.zeros(n, 2, 2, device=dev)
    m[:, 0, 0] = s * cos
    m[:, 0, 1] = s * (cos * tan - sin)
    m[:, 1, 0] = s * sin
    m[:, 1, 1] = s * (sin * tan + cos)

    # affine_grid ожидает ОБРАТНОЕ отображение: для пикселя результата — где его взять во входе
    m_inv = torch.linalg.inv(m.cpu()).to(dev)
    t = torch.stack([tx, ty], dim=1).unsqueeze(2)          # (N, 2, 1)
    theta = torch.cat([m_inv, -m_inv @ t], dim=2)           # (N, 2, 3)

    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def random_thickness(x: torch.Tensor, p_thick: float = 0.2, p_thin: float = 0.15) -> torch.Tensor:
    """Случайно утолщает (dilation) или утончает (erosion) штрихи части картинок.

    Dilation = max-pooling 3x3 со stride 1: каждый пиксель берёт максимум соседей, и линия расширяется.
    Erosion  = -max_pool(-x): берётся минимум соседей, и линия сужается.
    """
    n = x.shape[0]
    r = torch.rand(n, 1, 1, 1, device=x.device)
    thick = F.max_pool2d(x, 3, stride=1, padding=1)
    thin = -F.max_pool2d(-x, 3, stride=1, padding=1)
    out = torch.where(r < p_thick, thick, x)
    out = torch.where((r >= p_thick) & (r < p_thick + p_thin), thin, out)
    return out


def augment_batch(x: torch.Tensor) -> torch.Tensor:
    """Стандартная аугментация проекта: толщина штриха + аффинное искажение."""
    return random_affine(random_thickness(x)).clamp_(0, 1)
