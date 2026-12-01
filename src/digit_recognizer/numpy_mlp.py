"""Полносвязная нейросеть (MLP) «с нуля» на чистом NumPy.

Подробный вывод всех формул — в notebooks/03_numpy_neural_net.ipynb.

Архитектура для sizes=(784, 128, 10):
    X (N,784) -> [Linear W1,b1] -> Z1 (N,128) -> ReLU -> A1 -> [Linear W2,b2] -> Z2 (N,10) = логиты
    -> softmax -> P (N,10) вероятности -> cross-entropy с правильными ответами
"""

from __future__ import annotations

import numpy as np


def softmax(z: np.ndarray) -> np.ndarray:
    """Превращает логиты (N, K) в вероятности: каждая строка >= 0 и в сумме 1.

    Вычитание максимума по строке не меняет результат (сокращается в дроби),
    но защищает exp() от переполнения.
    """
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(probs: np.ndarray, y: np.ndarray) -> float:
    """Средняя по пачке величина -log(вероятность правильного класса)."""
    n = len(y)
    p_true = probs[np.arange(n), y]  # fancy indexing: для каждой строки i берём столбец y[i]
    return float(-np.log(p_true + 1e-12).mean())


def one_hot(y: np.ndarray, num_classes: int = 10) -> np.ndarray:
    return np.eye(num_classes, dtype=np.float32)[y]


class NumpyMLP:
    """MLP со слоями заданных размеров, ReLU между ними и softmax на выходе."""

    def __init__(self, sizes: tuple[int, ...] = (784, 128, 10), seed: int = 0):
        rng = np.random.default_rng(seed)
        self.sizes = sizes
        self.W: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            # Инициализация He: дисперсия 2/fan_in сохраняет масштаб сигнала при проходе через ReLU
            self.W.append((rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in)).astype(np.float32))
            self.b.append(np.zeros(fan_out, dtype=np.float32))

    # ---------- прямой проход ----------
    def forward(self, X: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """Возвращает логиты и список активаций каждого слоя (нужны для backprop)."""
        activations = [X]
        A = X
        last = len(self.W) - 1
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            Z = A @ W + b
            A = Z if i == last else np.maximum(Z, 0)  # ReLU на скрытых слоях
            activations.append(A)
        return A, activations

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return softmax(self.forward(X)[0])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[0].argmax(axis=1)

    # ---------- обратный проход ----------
    def loss_and_grads(self, X: np.ndarray, y: np.ndarray) -> tuple[float, list[np.ndarray], list[np.ndarray]]:
        """Считает loss и градиенты dL/dW, dL/db для всех слоёв (backpropagation)."""
        logits, acts = self.forward(X)
        P = softmax(logits)
        loss = cross_entropy(P, y)

        n = len(y)
        dZ = (P - one_hot(y, P.shape[1])) / n  # градиент softmax + cross-entropy по логитам
        dW: list[np.ndarray] = [None] * len(self.W)  # type: ignore[list-item]
        db: list[np.ndarray] = [None] * len(self.b)  # type: ignore[list-item]
        for i in reversed(range(len(self.W))):
            A_prev = acts[i]
            dW[i] = A_prev.T @ dZ
            db[i] = dZ.sum(axis=0)
            if i > 0:
                dA_prev = dZ @ self.W[i].T
                dZ = dA_prev * (acts[i] > 0)  # производная ReLU: 1, где вход был > 0
        return loss, dW, db

    def step(self, dW: list[np.ndarray], db: list[np.ndarray], lr: float) -> None:
        """Шаг градиентного спуска: параметр -= lr * градиент."""
        for i in range(len(self.W)):
            self.W[i] -= lr * dW[i]
            self.b[i] -= lr * db[i]

    def train_epoch(self, X: np.ndarray, y: np.ndarray, lr: float = 0.1, batch_size: int = 64,
                    rng: np.random.Generator | None = None) -> float:
        """Одна эпоха мини-пакетного SGD. Возвращает средний loss за эпоху."""
        rng = rng or np.random.default_rng()
        perm = rng.permutation(len(X))
        losses = []
        for start in range(0, len(X), batch_size):
            idx = perm[start:start + batch_size]
            loss, dW, db = self.loss_and_grads(X[idx], y[idx])
            self.step(dW, db, lr)
            losses.append(loss)
        return float(np.mean(losses))
