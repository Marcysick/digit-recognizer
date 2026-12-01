"""Обучение и оценка моделей.

Запуск из терминала (обучает финальную CNN и сохраняет её в models/cnn.pt):

    digit-train --epochs 12
    # или
    python -m digit_recognizer.train --epochs 12
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import nn

from .augment import augment_batch
from .data import load_mnist, to_tensor, train_val_split
from .models import DigitCNN, count_parameters, save_model
from .utils import DEFAULT_MODEL_PATH, get_device, set_seed


@dataclass
class History:
    """Метрики по эпохам — по ним строим кривые обучения."""
    train_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    lr: list[float] = field(default_factory=list)


def iterate_batches(x: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool,
                    generator: torch.Generator | None = None):
    """Нарезает (x, y) на мини-пачки. При shuffle каждую эпоху новый порядок."""
    n = len(x)
    idx = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for start in range(0, n, batch_size):
        b = idx[start:start + batch_size]
        yield x[b], y[b]


@torch.no_grad()
def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor, device: torch.device,
             batch_size: int = 1000) -> tuple[float, float, np.ndarray]:
    """Возвращает (средний loss, accuracy, предсказания) на всём наборе.

    x — (N,1,28,28) float в [0,1] (может лежать на CPU), y — (N,) int64.
    """
    model.eval()  # выключает Dropout, BatchNorm использует накопленную статистику
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss, preds = 0.0, []
    for xb, yb in iterate_batches(x, y, batch_size, shuffle=False):
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        total_loss += loss_fn(logits, yb).item()
        preds.append(logits.argmax(1).cpu())
    preds_t = torch.cat(preds)
    acc = (preds_t == y.cpu()).float().mean().item()
    return total_loss / len(x), acc, preds_t.numpy()


def fit(
    model: nn.Module,
    x_train: torch.Tensor, y_train: torch.Tensor,
    x_val: torch.Tensor, y_val: torch.Tensor,
    epochs: int = 10,
    lr: float = 3e-3,
    batch_size: int = 128,
    weight_decay: float = 1e-4,
    augment: Callable[[torch.Tensor], torch.Tensor] | None = augment_batch,
    device: torch.device | None = None,
    seed: int = 42,
    verbose: bool = True,
) -> History:
    """Полный цикл обучения: AdamW + OneCycle расписание learning rate.

    Данные целиком переносятся на устройство один раз (MNIST маленький, ~200 МБ во float32),
    так обучение на GPU не упирается в копирование.
    """
    device = device or get_device()
    model.to(device)
    x_train, y_train = x_train.to(device), y_train.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = (len(x_train) + batch_size - 1) // batch_size
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=epochs, steps_per_epoch=steps_per_epoch
    )
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    hist = History()

    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        run_loss, run_correct, seen = 0.0, 0, 0
        for xb, yb in iterate_batches(x_train, y_train, batch_size, shuffle=True, generator=gen):
            if augment is not None:
                xb = augment(xb)
            logits = model(xb)
            loss = loss_fn(logits, yb)

            optimizer.zero_grad(set_to_none=True)  # 1. обнулить старые градиенты
            loss.backward()                         # 2. backprop: посчитать новые
            optimizer.step()                        # 3. сделать шаг по параметрам
            scheduler.step()                        # 4. обновить learning rate

            run_loss += loss.item() * len(yb)
            run_correct += (logits.argmax(1) == yb).sum().item()
            seen += len(yb)

        val_loss, val_acc, _ = evaluate(model, x_val, y_val, device)
        hist.train_loss.append(run_loss / seen)
        hist.train_acc.append(run_correct / seen)
        hist.val_loss.append(val_loss)
        hist.val_acc.append(val_acc)
        hist.lr.append(scheduler.get_last_lr()[0])
        if verbose:
            print(f"epoch {epoch:2d}/{epochs} | train loss {hist.train_loss[-1]:.4f} "
                  f"acc {hist.train_acc[-1]:.4f} | val loss {val_loss:.4f} acc {val_acc:.4f} "
                  f"| {time.perf_counter() - t0:.1f}s")
    return hist


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Обучение CNN для распознавания цифр MNIST")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--no-augment", action="store_true", help="обучать без аугментации")
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--device", default=None, help="mps / cuda / cpu (по умолчанию — лучшее доступное)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = get_device(args.device)
    print(f"Устройство: {device}")

    x, y = load_mnist(train=True)
    x_test, y_test = load_mnist(train=False)
    x_tr, y_tr, x_val, y_val = train_val_split(x, y, val_size=5000, seed=args.seed)
    print(f"train {len(x_tr)}, val {len(x_val)}, test {len(x_test)}")

    model = DigitCNN()
    print(f"Параметров в модели: {count_parameters(model):,}")

    hist = fit(
        model,
        to_tensor(x_tr), torch.from_numpy(y_tr),
        to_tensor(x_val), torch.from_numpy(y_val),
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
        augment=None if args.no_augment else augment_batch,
        device=device, seed=args.seed,
    )

    test_loss, test_acc, _ = evaluate(model, to_tensor(x_test), torch.from_numpy(y_test), device)
    print(f"\nTEST: loss {test_loss:.4f}, accuracy {test_acc:.4f} ({(1 - test_acc) * 10000:.0f} ошибок из 10000)")

    meta = {
        "test_accuracy": test_acc,
        "test_loss": test_loss,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "augment": not args.no_augment,
        "params": count_parameters(model),
    }
    save_model(model, args.out, meta)
    history_path = args.out.with_name(args.out.stem + "_history.json")
    history_path.write_text(json.dumps({**hist.__dict__, "meta": meta}, indent=2))
    print(f"Модель сохранена: {args.out}\nИстория обучения: {history_path}")


if __name__ == "__main__":
    main()
