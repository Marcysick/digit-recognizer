# ✍️ Digit Recognizer — распознавание рукописных чисел

Учебный pet-проект по компьютерному зрению, сделанный с нуля: от нейросети, написанной вручную на NumPy, до свёрточной сети на PyTorch и распознавания **многозначных чисел на фото** с помощью OpenCV.

- **99.56%** точности на тестовой выборке MNIST (44 ошибки из 10 000)
- распознаёт **целые числа** на фотографиях с тенями и шумом, а не только отдельные цифры
- веб-демо: нарисуй число мышкой или загрузи фото
- 8 Jupyter-ноутбуков с подробным разбором теории и кода на каждом шаге

![Пайплайн распознавания](assets/pipeline.png)

## Результаты

![Сравнение моделей](assets/results.png)

| Модель | Где | Test accuracy | Параметров |
|---|---|---|---|
| Nearest centroid | [02](notebooks/02_baselines.ipynb) | 82.02% | — |
| kNN, k=3 | [02](notebooks/02_baselines.ipynb) | 97.02% | хранит весь train |
| Softmax-регрессия (NumPy) | [03](notebooks/03_numpy_neural_net.ipynb) | 92.03% | 7 850 |
| MLP 784–128–10, **написан с нуля на NumPy** | [03](notebooks/03_numpy_neural_net.ipynb) | 97.52% | 101 770 |
| MLP (PyTorch, Adam) | [04](notebooks/04_pytorch_basics.ipynb) | 97.80% | 101 770 |
| SimpleCNN (2 свёрточных слоя) | [05](notebooks/05_cnn.ipynb) | 98.98% | 20 490 |
| **DigitCNN** + BatchNorm + Dropout + аугментация | [06](notebooks/06_evaluation.ipynb) | **99.56%** | 468 010 |

Обучение финальной модели — около 1.5 минуты на Apple M3 (GPU через MPS).

## Быстрый старт

```bash
git clone <URL этого репозитория>
cd digit-recognizer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Обученная модель уже лежит в `models/cnn.pt`, поэтому распознавание работает сразу.

**Распознать число на картинке:**
```bash
digit-predict examples/number_2026.jpg
# examples/number_2026.jpg: 2026   [2:1.00, 0:1.00, 2:1.00, 6:1.00]

digit-predict my_photo.jpg --save annotated.png   # сохранить картинку с рамками
```

**Веб-демо** (рисование мышкой + загрузка фото):
```bash
python app.py
# открыть http://127.0.0.1:7860
```

**Переобучить модель** (MNIST скачается автоматически, ~12 МБ):
```bash
digit-train --epochs 12
digit-train --no-augment --out models/cnn_noaug.pt   # для сравнения без аугментации
```

**Из Python:**
```python
import cv2
from digit_recognizer.predict import DigitRecognizer

rec = DigitRecognizer()
result = rec.read_number(cv2.imread("photo.jpg"))
print(result.number, result.confidences)
```

## Как это работает

### 1. Модель: DigitCNN

```
вход 1×28×28 → Normalize
→ [Conv3×3 → BN → ReLU] ×2, 32 канала → MaxPool   → 32×14×14
→ [Conv3×3 → BN → ReLU] ×2, 64 канала → MaxPool   → 64×7×7
→ Flatten → Dropout → Linear(3136→128) → ReLU → Dropout → Linear(128→10)
```

- **Оптимизация:** AdamW (weight decay 1e-4) + расписание learning rate OneCycle, 12 эпох, batch 128.
- **Аугментация прямо на GPU** ([`augment.py`](src/digit_recognizer/augment.py)): случайные поворот ±12°, наклон ±10°, масштаб 0.85–1.15, сдвиг ±12% (через `affine_grid` / `grid_sample`), утолщение и утончение штриха (морфология через max-pooling). Именно аугментация делает модель устойчивой к «неаккуратным» цифрам с реальных фото.

### 2. От фото к цифрам: классическое CV ([`preprocess.py`](src/digit_recognizer/preprocess.py))

1. **Оттенки серого.** Если фон тёмный, изображение инвертируется.
2. **Выравнивание освещения:** фон оценивается морфологическим закрытием большим ядром (оно стирает тонкие штрихи и оставляет тени), затем изображение делится на фон.
3. **Бинаризация** порогом Оцу.
4. **Сегментация:** компоненты связности, отсев шума по площади и высоте, склейка разорванных частей одной цифры, сортировка слева направо.
5. **Приведение к формату MNIST:** нормализация толщины штриха (через distance transform), вписывание в 20×20 с сохранением пропорций, центрирование по центру масс в поле 28×28. Ровно так готовили сам MNIST.

## Учебные ноутбуки

Проект задуман как курс: каждый ноутбук объясняет теорию, показывает код и результаты, а в конце даёт вопросы и задания.

| # | Ноутбук | О чём |
|---|---|---|
| 0 | [Окружение и NumPy](notebooks/00_setup_and_numpy.ipynb) | массивы, оси, broadcasting, `X @ W + b`, упражнения с решениями |
| 1 | [Данные MNIST](notebooks/01_data_exploration.ipynb) | устройство датасета, баланс классов, «средние цифры», train / val / test |
| 2 | [Baseline-модели](notebooks/02_baselines.ipynb) | accuracy, nearest centroid, kNN, матрица ошибок, чувствительность к сдвигу |
| 3 | [Нейросеть с нуля на NumPy](notebooks/03_numpy_neural_net.ipynb) | softmax, cross-entropy, градиентный спуск, **вывод backprop**, проверка градиентов |
| 4 | [PyTorch](notebooks/04_pytorch_basics.ipynb) | тензоры, autograd (и сверка с ручными формулами), `nn.Module`, DataLoader, SGD vs Adam |
| 5 | [Свёрточные сети](notebooks/05_cnn.ipynb) | свёртка руками, padding/stride/каналы, pooling, фильтры и карты признаков, MLP vs CNN |
| 6 | [Анализ модели](notebooks/06_evaluation.ipynb) | кривые обучения, аугментация, OneCycle, precision/recall, галерея ошибок, переобучение |
| 7 | [Числа на фото](notebooks/07_real_photos.ipynb) | OpenCV-пайплайн шаг за шагом, ограничения и идеи развития |

![Примеры MNIST](assets/mnist_samples.png)

## Структура проекта

```
digit-recognizer/
├── src/digit_recognizer/     # пакет с переиспользуемым кодом
│   ├── data.py               # загрузка MNIST, train/val split
│   ├── numpy_mlp.py          # нейросеть на чистом NumPy (forward + backprop)
│   ├── models.py             # MLP и DigitCNN на PyTorch, save/load
│   ├── augment.py            # аугментации на GPU
│   ├── train.py              # цикл обучения, оценка, CLI digit-train
│   ├── preprocess.py         # OpenCV: фото -> цифры в формате MNIST
│   └── predict.py            # распознавание числа, CLI digit-predict
├── notebooks/                # 00–07: учебные ноутбуки с результатами
├── models/cnn.pt             # обученная модель (+ история обучения)
├── examples/                 # примеры «фото» чисел
├── scripts/                  # генерация примеров и картинок для README
├── tests/                    # pytest: проверка градиентов, моделей, OpenCV-пайплайна
├── app.py                    # веб-демо на Gradio
└── requirements.txt
```

## Тесты

```bash
pytest
```

Среди прочего тесты проверяют, что backprop в NumPy-сети совпадает с численным градиентом, что пайплайн находит цифры на тёмном и светлом фоне и что все числа из `examples/` распознаются верно.

## Ограничения

- цифры должны быть написаны **раздельно** (слитные распознаются как одна);
- одна строка, без сильной перспективы;
- модель знает только цифры 0–9.

Идеи развития — в конце [ноутбука 07](notebooks/07_real_photos.ipynb).

## Стек

Python 3.13 · NumPy · PyTorch (MPS) · torchvision · OpenCV · scikit-learn · Matplotlib · Gradio · pytest

## Лицензия

[MIT](LICENSE). Датасет MNIST: Y. LeCun, C. Cortes, C. J. C. Burges.
