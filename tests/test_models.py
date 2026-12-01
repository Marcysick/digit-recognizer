import torch

from digit_recognizer.augment import augment_batch, random_affine
from digit_recognizer.models import MLP, DigitCNN, load_model, save_model


def test_output_shapes():
    x = torch.rand(5, 1, 28, 28)
    for model in (MLP(), DigitCNN()):
        model.eval()
        assert model(x).shape == (5, 10)


def test_save_and_load_roundtrip(tmp_path):
    model = DigitCNN().eval()
    x = torch.rand(3, 1, 28, 28)
    path = tmp_path / "m.pt"
    save_model(model, path, {"note": "test"})
    loaded, meta = load_model(path)
    assert meta["note"] == "test"
    assert torch.allclose(model(x), loaded(x), atol=1e-6)


def test_augmentation_keeps_shape_and_range():
    x = torch.zeros(4, 1, 28, 28)
    x[:, :, 10:18, 12:16] = 1
    out = augment_batch(x)
    assert out.shape == x.shape
    assert out.min() >= 0 and out.max() <= 1


def test_affine_without_distortion_is_identity():
    x = torch.rand(2, 1, 28, 28)
    out = random_affine(x, max_rotate=0, max_shear=0, scale=(1, 1), max_shift=0)
    assert torch.allclose(out, x, atol=1e-5)
