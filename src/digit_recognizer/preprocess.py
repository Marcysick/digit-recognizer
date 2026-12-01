"""Классическое компьютерное зрение (OpenCV): фото числа -> отдельные цифры в формате MNIST.

Пайплайн (каждый шаг подробно разобран в notebooks/07_real_photos.ipynb):

    1. to_gray            — цвет не важен, оставляем яркость
    2. flatten_background — убираем неравномерное освещение (тени, градиент)
    3. binarize           — порог Оцу: каждый пиксель становится «чернилами» или «фоном»
    4. find_digit_boxes   — компоненты связности -> рамки цифр, отсев шума, сортировка слева направо
    5. to_mnist_format    — каждую цифру приводим к виду MNIST: 20x20 в рамке 28x28,
                            центр масс в центре картинки, толщина штриха как в MNIST
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class DigitCrop:
    image: np.ndarray            # (28, 28) float32 в [0, 1], чернила = 1, как в MNIST
    box: tuple[int, int, int, int]  # (x, y, w, h) в координатах исходного изображения


@dataclass
class ExtractionResult:
    digits: list[DigitCrop]
    steps: dict[str, np.ndarray] = field(default_factory=dict)  # промежуточные картинки для отладки


# ---------------------------------------------------------------- шаги пайплайна

def to_gray(image: np.ndarray) -> np.ndarray:
    """BGR / BGRA / RGB / gray -> одноканальная uint8. Прозрачный фон считается белым."""
    if image.ndim == 2:
        gray = image
    elif image.shape[2] == 4:
        rgb = image[..., :3].astype(np.float32)
        alpha = image[..., 3:4].astype(np.float32) / 255.0
        composed = rgb * alpha + 255.0 * (1 - alpha)  # накладываем на белую бумагу
        gray = cv2.cvtColor(composed.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if gray.dtype != np.uint8:
        gray = np.clip(gray, 0, 255).astype(np.uint8)
    return gray


def ensure_dark_ink(gray: np.ndarray) -> np.ndarray:
    """Если фон тёмный (например, мел на доске), инвертируем, чтобы чернила были тёмными на светлом."""
    return 255 - gray if np.median(gray) < 128 else gray


def flatten_background(gray: np.ndarray) -> np.ndarray:
    """Выравнивание освещения.

    Морфологическое закрытие (closing) большим ядром «стирает» тёмные тонкие штрихи и
    оставляет только плавно меняющийся фон (бумагу с тенями). Делим картинку на этот фон:
    там, где бумага, получается ~1, где чернила — заметно меньше 1, независимо от освещения.
    """
    k = max(15, (min(gray.shape) // 6) | 1)  # нечётный размер, заметно больше толщины штриха
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background, (0, 0), k / 4)
    flat = gray.astype(np.float32) / np.maximum(background.astype(np.float32), 1.0)
    return np.clip(flat * 255.0, 0, 255).astype(np.uint8)


def binarize(flat: np.ndarray) -> np.ndarray:
    """Порог Оцу: сам подбирает порог, лучше всего разделяющий гистограмму на 2 группы.

    THRESH_BINARY_INV: чернила (тёмное) -> 255, фон -> 0. Так удобнее: объекты «белые».
    """
    blurred = cv2.GaussianBlur(flat, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Если контраста почти нет (пустой лист), Оцу находит «границу» в шуме — проверяем:
    ink = flat[binary > 0]
    paper = flat[binary == 0]
    if ink.size == 0 or paper.size == 0 or float(paper.mean()) - float(ink.mean()) < 40:
        return np.zeros_like(binary)
    # Закрытие маленьким ядром склеивает случайные разрывы в штрихах
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return binary


def find_digit_boxes(binary: np.ndarray, min_rel_height: float = 0.35,
                     min_rel_area: float = 0.04) -> list[tuple[tuple[int, int, int, int], list[int]]]:
    """Находит цифры как группы компонент связности.

    Возвращает список (box, labels): рамку цифры и номера компонент, из которых она состоит.
    Компонента связности — набор белых пикселей, соединённых друг с другом.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    comps = []
    for i in range(1, n):  # 0 — это фон
        x, y, w, h, area = stats[i]
        comps.append({"box": [x, y, x + w, y + h], "area": area, "labels": [i]})
    if not comps:
        return []

    # Отсев шума: слишком маленькие по площади относительно самой крупной компоненты
    max_area = max(c["area"] for c in comps)
    comps = [c for c in comps if c["area"] >= min_rel_area * max_area]

    # Склейка кусочков одной цифры (например, «5» с оторванной шапкой):
    # если компоненты сильно перекрываются по горизонтали — это одна цифра
    comps.sort(key=lambda c: c["box"][0])
    merged: list[dict] = []
    for c in comps:
        if merged:
            m = merged[-1]
            overlap = min(m["box"][2], c["box"][2]) - max(m["box"][0], c["box"][0])
            narrower = min(m["box"][2] - m["box"][0], c["box"][2] - c["box"][0])
            if overlap > 0.5 * narrower:
                m["box"] = [min(m["box"][0], c["box"][0]), min(m["box"][1], c["box"][1]),
                            max(m["box"][2], c["box"][2]), max(m["box"][3], c["box"][3])]
                m["area"] += c["area"]
                m["labels"] += c["labels"]
                continue
        merged.append({"box": list(c["box"]), "area": c["area"], "labels": list(c["labels"])})

    # Отсев по высоте: цифры в одном числе примерно одного роста, точки и черточки ниже
    max_h = max(m["box"][3] - m["box"][1] for m in merged)
    result = []
    for m in merged:
        x0, y0, x1, y1 = m["box"]
        if (y1 - y0) >= min_rel_height * max_h:
            result.append(((int(x0), int(y0), int(x1 - x0), int(y1 - y0)), m["labels"]))
    return result


def normalize_stroke(crop: np.ndarray, target_ratio: float = 0.12) -> np.ndarray:
    """Утолщает слишком тонкие линии: в MNIST толщина штриха ~12% от высоты цифры.

    Толщину оцениваем через distance transform: для каждого пикселя линии — расстояние
    до ближайшего фона. Максимум по «хребту» линии ≈ половина толщины.
    """
    h = crop.shape[0]
    dist = cv2.distanceTransform((crop > 0).astype(np.uint8), cv2.DIST_L2, 3)
    ridge = dist[dist > 0]
    if ridge.size == 0:
        return crop
    stroke = 2.0 * float(np.percentile(ridge, 90))
    target = target_ratio * h
    if stroke < target:
        k = int(round(target - stroke)) | 1
        crop = cv2.dilate(crop, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return crop


def to_mnist_format(crop: np.ndarray, box_size: int = 20, out_size: int = 28) -> np.ndarray:
    """Приводит вырезанную цифру (uint8, чернила=255) к формату MNIST.

    Так же, как готовили сам MNIST: цифру вписывают в 20x20 с сохранением пропорций,
    кладут на поле 28x28 и сдвигают так, чтобы центр масс пикселей оказался в центре.
    """
    h, w = crop.shape
    pad = max(h, w) // 10 + 2
    crop = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    crop = normalize_stroke(crop)
    ys, xs = np.nonzero(crop)
    crop = crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    h, w = crop.shape
    scale = box_size / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    # INTER_AREA при уменьшении усредняет пиксели: края становятся серыми, как в MNIST
    small = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    canvas = np.zeros((out_size, out_size), dtype=np.float32)
    y0, x0 = (out_size - new_h) // 2, (out_size - new_w) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = small

    # Сдвиг центра масс в центр
    total = canvas.sum()
    if total > 0:
        yy, xx = np.indices(canvas.shape)
        cy, cx = (yy * canvas).sum() / total, (xx * canvas).sum() / total
        shift = np.float32([[1, 0, out_size / 2 - 0.5 - cx], [0, 1, out_size / 2 - 0.5 - cy]])
        canvas = cv2.warpAffine(canvas, shift, (out_size, out_size), flags=cv2.INTER_LINEAR, borderValue=0)
    return np.clip(canvas, 0, 1)


# ---------------------------------------------------------------- всё вместе

def extract_digits(image: np.ndarray, keep_steps: bool = False) -> ExtractionResult:
    """Главная функция: изображение (BGR/RGB/gray, uint8) -> цифры в формате MNIST слева направо."""
    gray = ensure_dark_ink(to_gray(image))
    flat = flatten_background(gray)
    binary = binarize(flat)

    n, labels = cv2.connectedComponents(binary, connectivity=8)
    digits = []
    for (x, y, w, h), comp_labels in find_digit_boxes(binary):
        region = labels[y:y + h, x:x + w]
        # Берём только пиксели «своих» компонент: соседняя цифра в рамку не попадёт
        crop = np.where(np.isin(region, comp_labels), 255, 0).astype(np.uint8)
        digits.append(DigitCrop(image=to_mnist_format(crop), box=(x, y, w, h)))

    steps = {"gray": gray, "flat": flat, "binary": binary} if keep_steps else {}
    return ExtractionResult(digits=digits, steps=steps)
