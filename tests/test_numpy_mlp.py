"""Проверяем, что backprop в NumPy-сети посчитан правильно: сравниваем с численным градиентом."""

import numpy as np

from digit_recognizer.numpy_mlp import NumpyMLP, cross_entropy, softmax


def test_softmax_rows_sum_to_one_and_stable():
    z = np.array([[1.0, 2.0, 3.0], [1000.0, 1000.0, 1000.0]])  # второе без вычитания max дало бы inf
    p = softmax(z)
    assert np.allclose(p.sum(axis=1), 1)
    assert np.allclose(p[1], 1 / 3)


def test_cross_entropy_perfect_and_uniform():
    y = np.array([0, 1])
    assert cross_entropy(np.array([[1.0, 0.0], [0.0, 1.0]]), y) < 1e-6
    assert np.isclose(cross_entropy(np.full((2, 2), 0.5), y), np.log(2))


def test_backprop_matches_numerical_gradient():
    rng = np.random.default_rng(0)
    net = NumpyMLP(sizes=(6, 5, 3), seed=1)
    for i in range(len(net.W)):  # float64 для точного сравнения
        net.W[i] = net.W[i].astype(np.float64)
        net.b[i] = net.b[i].astype(np.float64) + 0.01
    X = rng.normal(size=(4, 6))
    y = np.array([0, 2, 1, 2])

    _, dW, db = net.loss_and_grads(X, y)

    eps = 1e-6
    for params, grads in ((net.W, dW), (net.b, db)):
        for p, g in zip(params, grads):
            num = np.zeros_like(p)
            it = np.nditer(p, flags=["multi_index"])
            for _ in it:
                idx = it.multi_index
                old = p[idx]
                p[idx] = old + eps
                lp = cross_entropy(softmax(net.forward(X)[0]), y)
                p[idx] = old - eps
                lm = cross_entropy(softmax(net.forward(X)[0]), y)
                p[idx] = old
                num[idx] = (lp - lm) / (2 * eps)
            assert np.allclose(g, num, atol=1e-6), np.abs(g - num).max()


def test_training_reduces_loss():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 10)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int64)  # простая разделимая задача
    net = NumpyMLP(sizes=(10, 16, 2), seed=0)
    first = net.train_epoch(X, y, lr=0.1, batch_size=20, rng=rng)
    for _ in range(20):
        last = net.train_epoch(X, y, lr=0.1, batch_size=20, rng=rng)
    assert last < first
    assert (net.predict(X) == y).mean() > 0.95
