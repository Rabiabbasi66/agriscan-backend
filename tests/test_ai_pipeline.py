"""AI pipeline unit tests that do not need the heavy model weights.

Covers preprocessing guards (format, size, EXIF handling), multi-crop tile
rules, class-name parsing, and the blur quality floor.
"""
import io

import numpy as np
import pytest
from PIL import Image

from app.services.disease_predictor import (
    MAX_INFERENCE_EDGE,
    DiseasePredictor,
    InvalidImageError,
    ModelNotReadyError,
    _crop_tiles,
    _parse_class_name,
    verify_model_checksum,
)
from app.services.domain_guard import DomainGuard


def _image_bytes(size=(64, 64), fmt="PNG", mode="RGB", color=(40, 120, 40)):
    buffer = io.BytesIO()
    Image.new(mode, size, color).save(buffer, format=fmt)
    return buffer.getvalue()


def test_parse_class_name_splits_crop_and_disease():
    parsed = _parse_class_name("Tomato___Early_blight")
    assert parsed == {"crop": "Tomato", "disease": "Early blight"}


def test_parse_class_name_handles_plain_label():
    parsed = _parse_class_name("Healthy")
    assert parsed == {"crop": "Unknown", "disease": "Healthy"}


def test_crop_tiles_skips_small_closeups():
    image = Image.new("RGB", (300, 300))
    assert _crop_tiles(image) == []


def test_crop_tiles_returns_four_overlapping_tiles_for_large_image():
    image = Image.new("RGB", (1000, 800))
    tiles = _crop_tiles(image)
    assert len(tiles) == 4
    assert all(tile.size == (600, 480) for tile in tiles)


def test_preprocess_rejects_non_image_bytes():
    predictor = object.__new__(DiseasePredictor)
    with pytest.raises(InvalidImageError):
        predictor._preprocess(b"not an image at all")


def test_preprocess_rejects_unsupported_format():
    predictor = object.__new__(DiseasePredictor)
    with pytest.raises(InvalidImageError):
        predictor._preprocess(_image_bytes(fmt="GIF"))


def test_preprocess_rejects_image_over_pixel_limit_before_decode(monkeypatch):
    import app.services.disease_predictor as predictor_module

    monkeypatch.setattr(predictor_module, "MAX_IMAGE_PIXELS", 100)
    predictor = object.__new__(DiseasePredictor)
    with pytest.raises(InvalidImageError, match="too large"):
        predictor._preprocess(_image_bytes(size=(20, 20)))


def test_preprocess_downscales_large_image_and_converts_to_rgb():
    predictor = object.__new__(DiseasePredictor)
    image = predictor._preprocess(_image_bytes(size=(1600, 800)))
    assert image.mode == "RGB"
    assert max(image.size) == MAX_INFERENCE_EDGE
    assert image.size == (MAX_INFERENCE_EDGE, MAX_INFERENCE_EDGE // 2)


def test_preprocess_applies_exif_orientation():
    # A portrait photo stored as landscape with EXIF orientation 6 (rotate 90).
    exif = Image.Exif()
    exif[0x0112] = 6
    buffer = io.BytesIO()
    Image.new("RGB", (200, 100), (30, 160, 30)).save(buffer, format="JPEG", exif=exif)
    predictor = object.__new__(DiseasePredictor)
    image = predictor._preprocess(buffer.getvalue())
    assert image.size == (100, 200)


def test_model_checksum_accepts_matching_digest_and_rejects_mismatch(tmp_path):
    import hashlib

    weights = tmp_path / "best.pt"
    weights.write_bytes(b"test-weight-bytes")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    verify_model_checksum(weights, "")  # unset check is a no-op
    verify_model_checksum(weights, digest)
    verify_model_checksum(weights, digest.upper())
    with pytest.raises(ModelNotReadyError):
        verify_model_checksum(weights, "0" * 64)


def test_blur_variance_rejects_flat_image_and_accepts_textured_image():
    flat = Image.new("RGB", (128, 128), (60, 120, 60))
    assert DomainGuard.blur_variance(flat) < 1.0

    rng = np.random.default_rng(7)
    noisy = Image.fromarray(rng.integers(0, 255, (128, 128, 3), dtype=np.uint8))
    assert DomainGuard.blur_variance(noisy) > 100.0


def test_feature_capture_hook_survives_model_deepcopy():
    """Regression: Ultralytics deep-copies the model on predict(). A bound
    method hook pulled in the predictor's threading lock and raised
    TypeError: cannot pickle '_thread.lock' object on every real call."""
    import copy

    import torch

    from app.services.disease_predictor import _feature_capture_hook

    buffer = {"features": None}
    model = torch.nn.Sequential(torch.nn.Linear(4, 2))
    model[0].register_forward_pre_hook(_feature_capture_hook(buffer))

    cloned = copy.deepcopy(model)
    cloned(torch.ones(3, 4))

    assert buffer["features"] is not None
    assert tuple(buffer["features"].shape) == (3, 4)


def test_default_model_checksums_match_bundled_artifacts(monkeypatch):
    """The default digests must verify the committed weights and reference
    files; a changed artifact or stale default fails this test."""
    from app.config import Settings
    from app.services.disease_predictor import BACKEND_DIR
    from app.services.domain_guard import verify_artifact_checksum

    for key in ("MODEL_SHA256", "PLANT_GATE_SHA256", "DOMAIN_REFERENCE_SHA256"):
        monkeypatch.delenv(key, raising=False)
    settings = Settings(_env_file=None)

    assert len(settings.MODEL_SHA256) == 64
    assert len(settings.PLANT_GATE_SHA256) == 64
    assert len(settings.DOMAIN_REFERENCE_SHA256) == 64
    verify_model_checksum(BACKEND_DIR / "models" / "best.pt", settings.MODEL_SHA256)
    verify_artifact_checksum(BACKEND_DIR / "yolov8n-cls.pt", settings.PLANT_GATE_SHA256)
    verify_artifact_checksum(
        BACKEND_DIR / "models" / "domain_guard.npz",
        settings.DOMAIN_REFERENCE_SHA256,
    )
