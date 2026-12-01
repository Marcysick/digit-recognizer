"""Распознавание числа на изображении.

Из терминала:

    digit-predict examples/number.png
    digit-predict photo.jpg --save annotated.png

Из Python:

    from digit_recognizer.predict import DigitRecognizer
    rec = DigitRecognizer()
    result = rec.read_number(cv2.imread("photo.jpg"))
    print(result.number)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .models import load_model
from .preprocess import DigitCrop, extract_digits
from .utils import DEFAULT_MODEL_PATH, get_device


@dataclass
class NumberResult:
    number: str                    # распознанное число строкой, например "2026"
    digits: list[int]
    confidences: list[float]       # вероятность выбранной цифры для каждой позиции
    probabilities: np.ndarray      # (K, 10) полные распределения
    crops: list[DigitCrop]


class DigitRecognizer:
    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH, device: str | None = None):
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Модель не найдена: {model_path}. Сначала обучите её: `digit-train`"
            )
        self.device = get_device(device)
        self.model, self.meta = load_model(model_path, self.device)

    @torch.no_grad()
    def predict_proba(self, images: np.ndarray) -> np.ndarray:
        """images: (K, 28, 28) float в [0,1] -> (K, 10) вероятности."""
        if len(images) == 0:
            return np.zeros((0, 10), dtype=np.float32)
        x = torch.as_tensor(np.asarray(images, dtype=np.float32)).unsqueeze(1).to(self.device)
        return torch.softmax(self.model(x), dim=1).cpu().numpy()

    def read_number(self, image: np.ndarray) -> NumberResult:
        """image: картинка OpenCV (BGR) или ч/б, uint8."""
        crops = extract_digits(image).digits
        probs = self.predict_proba(np.stack([c.image for c in crops]) if crops else np.zeros((0, 28, 28)))
        digits = probs.argmax(axis=1).tolist() if len(probs) else []
        conf = probs.max(axis=1).tolist() if len(probs) else []
        return NumberResult("".join(map(str, digits)), digits, conf, probs, crops)


def annotate(image: np.ndarray, result: NumberResult) -> np.ndarray:
    """Рисует рамки и распознанные цифры поверх изображения (BGR)."""
    out = image.copy()
    if out.ndim == 2:
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
    elif out.shape[2] == 4:
        out = cv2.cvtColor(out, cv2.COLOR_BGRA2BGR)
    thickness = max(2, min(out.shape[:2]) // 200)
    for crop, d, p in zip(result.crops, result.digits, result.confidences):
        x, y, w, h = crop.box
        color = (40, 170, 40) if p >= 0.9 else (0, 140, 255)  # зелёный — уверенно, оранжевый — сомнительно
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
        scale = max(0.6, h / 60)
        cv2.putText(out, f"{d}", (x, max(0, y - int(8 * scale))), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thickness + 1, cv2.LINE_AA)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Распознать число на изображении")
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--save", type=Path, default=None,
                        help="сохранить картинку с рамками (для нескольких файлов — папка)")
    args = parser.parse_args(argv)

    rec = DigitRecognizer(args.model)
    for path in args.images:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            print(f"{path}: не удалось прочитать файл")
            continue
        res = rec.read_number(image)
        conf = ", ".join(f"{d}:{p:.2f}" for d, p in zip(res.digits, res.confidences))
        print(f"{path}: {res.number or '(цифры не найдены)'}   [{conf}]")
        if args.save:
            target = args.save / f"{path.stem}_annotated.png" if len(args.images) > 1 else args.save
            target.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(target), annotate(image, res))


if __name__ == "__main__":
    main()
