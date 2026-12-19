"""Unit tests for preprocessing, CNN/CRNN models, and inference."""

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.config import IMAGE_SIZE, MODELS_DIR, NUM_CLASSES, SAMPLES_DIR
from src.model import HandwrittenCharCNN, HandwrittenCRNN
from src.preprocess import preprocess_character_image, segment_word_characters


def _make_synthetic_char_image() -> Image.Image:
    img = Image.new("L", (64, 64), color=255)
    draw = ImageDraw.Draw(img)
    draw.line([(20, 50), (32, 14), (44, 50)], fill=0, width=5)
    draw.line([(24, 36), (40, 36)], fill=0, width=4)
    return img


def test_preprocess_character_shape_and_range() -> None:
    arr = preprocess_character_image(_make_synthetic_char_image())
    assert arr.shape == (IMAGE_SIZE, IMAGE_SIZE)
    assert arr.dtype == np.float32
    assert 0.0 <= float(arr.min()) <= float(arr.max()) <= 1.0
    assert float(arr.max()) > 0.5


def test_word_segmentation_multiple_chars() -> None:
    canvas = Image.new("L", (140, 50), color=255)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([12, 10, 30, 40], outline=0, width=4)
    draw.line([(65, 10), (65, 40)], fill=0, width=4)
    draw.ellipse([95, 10, 120, 40], outline=0, width=4)

    segments = segment_word_characters(canvas)
    assert len(segments) == 3
    for bbox, crop in segments:
        assert len(bbox) == 4
        assert crop.shape == (IMAGE_SIZE, IMAGE_SIZE)


def test_cnn_and_crnn_forward() -> None:
    cnn = HandwrittenCharCNN(num_classes=NUM_CLASSES)
    x = torch.randn(4, 1, IMAGE_SIZE, IMAGE_SIZE)
    out = cnn(x)
    assert out.shape == (4, NUM_CLASSES)

    crnn = HandwrittenCRNN(num_classes=NUM_CLASSES)
    word_tensor = torch.randn(2, 1, IMAGE_SIZE, 120)
    seq_out = crnn(word_tensor)
    assert seq_out.ndim == 3
    assert seq_out.shape[0] == 2
    assert seq_out.shape[2] == NUM_CLASSES + 1


def test_predictor_if_trained() -> None:
    from src.predict import CharacterPredictor

    sample = SAMPLES_DIR / "sample_A.png"
    if not (MODELS_DIR / "best_cnn.pt").exists() or not sample.exists():
        return

    predictor = CharacterPredictor(MODELS_DIR)
    res = predictor.predict_character(sample)
    assert res["character"] in predictor.class_names
    assert 0.0 <= float(res["confidence"]) <= 1.0
