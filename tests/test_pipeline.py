"""Unit tests for preprocessing, CNN/CRNN models, and inference."""

import numpy as np
import torch
from PIL import Image, ImageDraw

from src.config import IMAGE_SIZE, MODELS_DIR, NUM_CLASSES, SAMPLES_DIR
from src.model import HandwrittenCharCNN, HandwrittenCRNN, HandwrittenResNetSE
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

    resnet = HandwrittenResNetSE(num_classes=NUM_CLASSES)
    assert resnet(x).shape == (4, NUM_CLASSES)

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


def test_webapp_auth_user_and_admin_flows(tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from web.server import app

    db_file = tmp_path / "test_ocr.db"
    monkeypatch.setenv("OCR_DB_PATH", str(db_file))
    monkeypatch.setenv("OCR_SECRET_KEY", "test-ocr-secret-key")

    with TestClient(app) as client:
        assert client.get("/api/history").status_code == 401
        assert client.get("/api/admin/overview").status_code == 401

        res_user = client.post("/api/auth/login", json={"username": "user", "password": "User@123"})
        assert res_user.status_code == 200
        assert res_user.json()["redirect_to"] == "/dashboard"
        assert client.get("/api/admin/overview").status_code == 403

        if (MODELS_DIR / "best_cnn.pt").exists() and (SAMPLES_DIR / "sample_A.png").exists():
            r_char = client.post(
                "/api/predict",
                data={"sample_name": "sample_A.png", "recognition_mode": "char", "source_type": "sample"},
            )
            assert r_char.status_code == 200
            assert r_char.json()["predicted_text"]

        if (MODELS_DIR / "best_cnn.pt").exists() and (SAMPLES_DIR / "sample_word_AI2026.png").exists():
            r_word = client.post(
                "/api/predict",
                data={"sample_name": "sample_word_AI2026.png", "recognition_mode": "word", "source_type": "sample"},
            )
            assert r_word.status_code == 200
            assert len(r_word.json()["characters"]) == 6

        assert client.post("/api/auth/logout").status_code == 200
        res_admin = client.post("/api/auth/login", json={"username": "admin", "password": "Admin@123"})
        assert res_admin.status_code == 200
        assert res_admin.json()["redirect_to"] == "/admin"
        assert client.get("/api/admin/overview").status_code == 200
