import cv2
import numpy as np
import pytest

from digit_recognizer.preprocess import extract_digits, to_mnist_format
from digit_recognizer.utils import DEFAULT_MODEL_PATH, PROJECT_ROOT


def draw_number(text: str, dark_on_light: bool = True) -> np.ndarray:
    img = np.full((200, 120 * len(text) + 80), 235, np.uint8)
    for i, ch in enumerate(text):
        cv2.putText(img, ch, (40 + i * 120, 150), cv2.FONT_HERSHEY_SIMPLEX, 4, 30, 12, cv2.LINE_AA)
    return img if dark_on_light else 255 - img


@pytest.mark.parametrize("dark_on_light", [True, False])
def test_finds_every_digit_left_to_right(dark_on_light):
    result = extract_digits(draw_number("4071", dark_on_light))
    assert len(result.digits) == 4
    xs = [d.box[0] for d in result.digits]
    assert xs == sorted(xs)
    for d in result.digits:
        assert d.image.shape == (28, 28)
        assert 0 <= d.image.min() and d.image.max() <= 1


def test_blank_page_has_no_digits():
    noise = np.random.default_rng(0).normal(230, 3, size=(300, 400)).clip(0, 255).astype(np.uint8)
    assert extract_digits(noise).digits == []


def test_mnist_format_is_centered():
    crop = np.zeros((100, 40), np.uint8)
    crop[:, 15:25] = 255  # вертикальная палочка
    out = to_mnist_format(crop)
    total = out.sum()
    cy = (np.indices(out.shape)[0] * out).sum() / total
    cx = (np.indices(out.shape)[1] * out).sum() / total
    assert abs(cy - 13.5) < 1 and abs(cx - 13.5) < 1
    rows = np.nonzero(out.max(axis=1) > 0.1)[0]
    assert 18 <= rows.max() - rows.min() + 1 <= 22  # высота цифры ~20 пикселей, как в MNIST


@pytest.mark.skipif(not DEFAULT_MODEL_PATH.exists(), reason="нет обученной модели")
@pytest.mark.parametrize("name,expected", [
    ("number_2026.jpg", "2026"),
    ("number_31415926.jpg", "31415926"),
    ("number_phone.jpg", "890571436"),
])
def test_end_to_end_on_examples(name, expected):
    from digit_recognizer.predict import DigitRecognizer

    image = cv2.imread(str(PROJECT_ROOT / "examples" / name))
    assert DigitRecognizer(device="cpu").read_number(image).number == expected
