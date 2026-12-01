"""digit_recognizer — распознавание рукописных цифр и чисел.

Модули:
    utils       — пути проекта, выбор устройства (MPS/CUDA/CPU), seed
    data        — загрузка MNIST и разбиение на train/val
    numpy_mlp   — нейросеть «с нуля» на NumPy (этап 3)
    models      — MLP и CNN на PyTorch, сохранение/загрузка
    augment     — аугментации прямо на GPU (повороты, сдвиги, толщина штриха)
    train       — цикл обучения и оценка качества, CLI `digit-train`
    preprocess  — OpenCV: фото числа -> отдельные цифры в формате MNIST
    predict     — распознавание числа на картинке, CLI `digit-predict`
"""

__version__ = "1.0.0"
