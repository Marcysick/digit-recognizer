"""Картинки для README (папка assets/).

    python scripts/make_figures.py
"""

from __future__ import annotations

import cv2
import matplotlib.pyplot as plt
import numpy as np

from digit_recognizer.data import load_mnist
from digit_recognizer.predict import DigitRecognizer, annotate
from digit_recognizer.utils import PROJECT_ROOT

ASSETS = PROJECT_ROOT / "assets"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, BLUE_DARK, BLUE_LIGHT = "#2a78d6", "#184f95", "#86b6ef"

# Результаты из ноутбуков (test, 10 000 картинок)
RESULTS = [
    ("Nearest centroid (NumPy)", 0.8202),
    ("Softmax-регрессия (NumPy)", 0.9203),
    ("kNN, k=3 (scikit-learn)", 0.9702),
    ("MLP с нуля (NumPy)", 0.9752),
    ("MLP (PyTorch, Adam)", 0.9780),
    ("SimpleCNN", 0.9898),
    ("DigitCNN + аугментация", 0.9956),
]


def results_chart() -> None:
    names = [n for n, _ in RESULTS][::-1]
    errors = [round((1 - a) * 10000) for _, a in RESULTS][::-1]
    accs = [a for _, a in RESULTS][::-1]
    y = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(8, 3.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.hlines(y, 30, errors, color=BLUE_LIGHT, linewidth=2)
    colors = [BLUE_DARK if i == 0 else BLUE for i in range(len(names))]  # после разворота финальная модель — внизу (y=0)
    ax.scatter(errors, y, s=70, color=colors, zorder=3, edgecolor=SURFACE, linewidth=2)
    for yi, e, a in zip(y, errors, accs):
        ax.text(e * 1.12, yi, f"{e} ошибок · {a:.2%}", va="center", fontsize=9, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(30, 6000)
    ax.set_yticks(y, names, fontsize=9.5, color=INK)
    ax.set_xlabel("ошибок на 10 000 тестовых картинок (лог. шкала, меньше — лучше)", color=INK2, fontsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.set_title("Путь проекта: от простых моделей к CNN (MNIST test)", loc="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(ASSETS / "results.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def pipeline_figure(rec: DigitRecognizer) -> None:
    image = cv2.imread(str(PROJECT_ROOT / "examples" / "number_31415926.jpg"))
    res = rec.read_number(image)
    from digit_recognizer import preprocess as pp
    steps = pp.extract_digits(image, keep_steps=True).steps

    fig = plt.figure(figsize=(10, 6.2), facecolor="white")
    gs = fig.add_gridspec(4, len(res.crops), height_ratios=[1, 1, 1.15, 0.55], hspace=0.35)
    panels = [(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), "1. фото: тень, шум бумаги, тёмные чернила"),
              (steps["binary"], "2. выравнивание фона + порог Оцу"),
              (cv2.cvtColor(annotate(image, res), cv2.COLOR_BGR2RGB), f"3. компоненты связности → CNN → «{res.number}»")]
    for row, (img, title) in enumerate(panels):
        ax = fig.add_subplot(gs[row, :])
        ax.imshow(img, cmap="gray"); ax.set_title(title, loc="left", fontsize=10); ax.axis("off")
    for i, (c, d) in enumerate(zip(res.crops, res.digits)):
        ax = fig.add_subplot(gs[3, i])
        ax.imshow(c.image, cmap="gray"); ax.set_title(f"→ {d}", fontsize=9); ax.axis("off")
    fig.text(0.02, 0.13, "4. вход модели\n(MNIST 28×28)", fontsize=9, va="center")
    fig.savefig(ASSETS / "pipeline.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def mnist_samples() -> None:
    x, y = load_mnist(train=False)
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(3, 10, figsize=(8, 2.6))
    for d in range(10):
        for r, i in enumerate(rng.choice(np.flatnonzero(y == d), 3, replace=False)):
            axes[r, d].imshow(x[i], cmap="gray"); axes[r, d].axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(ASSETS / "mnist_samples.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    results_chart()
    pipeline_figure(DigitRecognizer(device="cpu"))
    mnist_samples()
    print("saved to", ASSETS)
