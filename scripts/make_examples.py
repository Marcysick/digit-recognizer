"""Генерирует примеры «фотографий» рукописных чисел в папку examples/.

Берём рукописные цифры из ТЕСТОВОЙ части MNIST (модель их не видела при обучении),
увеличиваем, превращаем в тёмные чернила на бумаге и добавляем «реальные» помехи:
неравномерное освещение, шум бумаги, лёгкое размытие и поворот.

    python scripts/make_examples.py
"""

from __future__ import annotations

import cv2
import numpy as np

from digit_recognizer.data import load_mnist
from digit_recognizer.utils import PROJECT_ROOT

OUT_DIR = PROJECT_ROOT / "examples"


def render_number(number: str, images: np.ndarray, labels: np.ndarray, rng: np.random.Generator,
                  digit_px: int = 150, shadow: float = 0.45, angle: float = 2.0) -> np.ndarray:
    gap = int(digit_px * 0.05)
    margin = digit_px // 2
    width = margin * 2 + len(number) * (digit_px + gap)
    height = digit_px + margin * 2
    ink = np.zeros((height, width), dtype=np.float32)  # 1 = чернила

    x = margin
    for ch in number:
        if ch == " ":
            x += digit_px // 2
            continue
        candidates = np.flatnonzero(labels == int(ch))
        img = images[rng.choice(candidates)].astype(np.float32) / 255.0
        big = cv2.resize(img, (digit_px, digit_px), interpolation=cv2.INTER_CUBIC)
        big = np.clip((big - 0.35) * 3.0, 0, 1)  # делаем края резче, как у ручки
        dy = int(rng.integers(-digit_px // 12, digit_px // 12 + 1))
        y = margin + dy
        ink[y:y + digit_px, x:x + digit_px] = np.maximum(ink[y:y + digit_px, x:x + digit_px], big)
        x += digit_px + gap + int(rng.integers(-gap, gap + 1))
    ink = ink[:, : x + margin]
    h, w = ink.shape

    # Бумага: светлый фон с зерном + чернила
    paper = 0.92 + rng.normal(0, 0.02, size=(h, w)).astype(np.float32)
    ink_color = 0.18
    img = paper * (1 - ink) + ink_color * ink

    # Неравномерное освещение: тень по диагонали
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    light = 1.0 - shadow * (xx / w * 0.7 + yy / h * 0.3)
    img = img * light

    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    img = cv2.warpAffine(img, rot, (w, h), borderMode=cv2.BORDER_REPLICATE)
    img = np.clip(img + rng.normal(0, 0.015, size=img.shape), 0, 1)

    gray = (img * 255).astype(np.uint8)
    # Лёгкий тёплый оттенок бумаги, чтобы картинка была «цветной фотографией»
    bgr = cv2.merge([gray * 0.93, gray * 0.97, gray * 1.0]).clip(0, 255).astype(np.uint8)
    return bgr


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    images, labels = load_mnist(train=False)
    rng = np.random.default_rng(7)
    examples = {
        "number_2026.jpg": dict(number="2026", shadow=0.45, angle=2.0),
        "number_31415926.jpg": dict(number="31415926", shadow=0.55, angle=-1.5),
        "number_phone.jpg": dict(number="8 905 714 36", shadow=0.35, angle=1.0, digit_px=110),
    }
    for name, kw in examples.items():
        img = render_number(images=images, labels=labels, rng=rng, **kw)
        cv2.imwrite(str(OUT_DIR / name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("saved", OUT_DIR / name, img.shape)


if __name__ == "__main__":
    main()
