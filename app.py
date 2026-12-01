"""Веб-демо: нарисуй число мышкой или загрузи фото — модель распознает его.

    python app.py
    # затем открой ссылку из терминала (обычно http://127.0.0.1:7860)
"""

from __future__ import annotations

import cv2
import gradio as gr
import numpy as np

from digit_recognizer.predict import DigitRecognizer, annotate

recognizer = DigitRecognizer()


def to_bgr(image) -> np.ndarray | None:
    """Gradio отдаёт RGB / RGBA numpy (или dict у Sketchpad) -> BGR, на белом фоне."""
    if image is None:
        return None
    if isinstance(image, dict):  # Sketchpad / ImageEditor: {"background", "layers", "composite"}
        image = image.get("composite")
        if image is None:
            return None
    image = np.asarray(image)
    if image.ndim == 2:
        return cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        rgb = image[..., :3].astype(np.float32)
        alpha = image[..., 3:4].astype(np.float32) / 255.0
        image = (rgb * alpha + 255.0 * (1 - alpha)).astype(np.uint8)  # прозрачное -> белая бумага
    return cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2BGR)


def recognize(image):
    bgr = to_bgr(image)
    if bgr is None:
        return "Нарисуй или загрузи число", None, []
    res = recognizer.read_number(bgr)
    if not res.digits:
        return "Цифры не найдены", None, []
    details = ", ".join(f"{d} ({p:.0%})" for d, p in zip(res.digits, res.confidences))
    annotated = cv2.cvtColor(annotate(bgr, res), cv2.COLOR_BGR2RGB)
    crops = [((c.image * 255).astype(np.uint8), f"{d}: {p:.0%}")
             for c, d, p in zip(res.crops, res.digits, res.confidences)]
    return f"## {res.number}\n{details}", annotated, crops


acc = recognizer.meta.get("test_accuracy")
description = (
    "CNN, обученная на MNIST"
    + (f" (точность на тесте {acc:.2%})" if acc else "")
    + ". Пиши цифры **раздельно**, тёмным по светлому. "
    "Ниже — что «видит» модель: каждая цифра в формате MNIST 28×28."
)

with gr.Blocks(title="Digit Recognizer") as demo:
    gr.Markdown("# ✍️ Распознавание рукописных чисел")
    gr.Markdown(description)
    with gr.Row():
        with gr.Column():
            with gr.Tab("Нарисовать"):
                sketch = gr.Sketchpad(type="numpy", label="Нарисуй число", canvas_size=(800, 300))
                btn_sketch = gr.Button("Распознать", variant="primary")
            with gr.Tab("Загрузить фото"):
                upload = gr.Image(type="numpy", label="Фото числа")
                btn_upload = gr.Button("Распознать", variant="primary")
                gr.Examples(
                    examples=["examples/number_2026.jpg", "examples/number_31415926.jpg",
                              "examples/number_phone.jpg"],
                    inputs=upload,
                )
        with gr.Column():
            result_md = gr.Markdown()
            annotated = gr.Image(label="Найденные цифры")
            gallery = gr.Gallery(label="Вход модели (28×28)", columns=8, height=160)

    outputs = [result_md, annotated, gallery]
    btn_sketch.click(recognize, inputs=sketch, outputs=outputs)
    btn_upload.click(recognize, inputs=upload, outputs=outputs)
    upload.upload(recognize, inputs=upload, outputs=outputs)

if __name__ == "__main__":
    demo.launch()
