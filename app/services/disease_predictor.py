# Inference for the trained PlantVillage classifier at backend/models/best.pt
# (YOLOv8n-cls, 38 classes, imgsz 224).
#
# Class names come from the checkpoint itself (model.names), never from a
# hand-maintained list that can drift from the weights.
#
# Weights are loaded once per process; predict() is guarded by a lock because a
# single Ultralytics model instance is not safe for concurrent calls.
from __future__ import annotations

import hashlib
import io
import logging
import threading
import time
from pathlib import Path

import numpy as np

from PIL import Image, ImageOps, UnidentifiedImageError

# Decompression-bomb guard: refuse images above 25 MP before decoding.
# The model sees at most 512 px (MAX_INFERENCE_EDGE), so a larger image only
# adds decode memory (about 75 MB of RGB pixels at 25 MP). Pillow's warning
# fires at this limit and its error at 2x, so the explicit header dimension
# check in _preprocess is still required before any decode.
MAX_IMAGE_PIXELS = 25_000_000
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

# FastAPI's threadpool can run many predictions at once. Only this many may
# decode a full-resolution bitmap at the same time, which bounds peak memory
# for concurrent large uploads.
_DECODE_CONCURRENCY = 2
_decode_semaphore = threading.BoundedSemaphore(_DECODE_CONCURRENCY)

from app.config import get_settings
from app.services.disease_info import get_category, get_disease_info

logger = logging.getLogger(__name__)

# Architecture of the deployed checkpoint (Ultralytics YOLOv8 nano classifier).
# Reported with every prediction so the UI never has to hardcode it.
MODEL_NAME = "YOLOv8n-cls"

# backend/ — weights are resolved relative to the package, not the shell CWD.
BACKEND_DIR = Path(__file__).resolve().parents[2]

# Pillow formats the scanner accepts. Must match the magic-byte check in
# app/routers/predict.py (JPEG, PNG, WebP).
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}

# Longest edge handed to the model. The classifier resizes to imgsz internally,
# so decoding a multi-megapixel drone frame only wastes CPU/bandwidth here.
MAX_INFERENCE_EDGE = 512


class InvalidImageError(ValueError):
    """The uploaded bytes are not a decodable, supported image."""


class ModelNotReadyError(RuntimeError):
    """The trained weights could not be loaded."""


class UnsupportedImageError(ValueError):
    """The image is decodable but is not a supported plant leaf."""


class DomainGuardUnavailableError(RuntimeError):
    """Validation is unavailable, so no image can be verified as supported."""


def verify_model_checksum(model_path: str | Path, expected: str | None) -> None:
    """Verify the weights against an optional SHA-256 hex digest.

    Empty/unset expected digest disables the check (local development).
    """
    if not expected:
        return
    digest = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
    if digest.lower() != expected.strip().lower():
        raise ModelNotReadyError(
            "Model checksum mismatch; the weights file may be corrupted or replaced"
        )


def _feature_capture_hook(buffer: dict):
    """Return a hook that stores the classifier embedding in ``buffer``.

    The hook must stay a plain function. A bound method would reference the
    predictor (and its threading lock), and Ultralytics deep-copies the model
    on every predict() call, which cannot copy a lock.
    """
    def _hook(_module, inputs):
        buffer["features"] = inputs[0].detach()

    return _hook


def _ordered_class_names(names) -> list[str]:
    """Return checkpoint class names in class-index order.

    Ultralytics stores names as {index: label}. Sort by numeric key instead of
    assuming contiguous 0..N-1 keys, so a checkpoint with a gap does not raise
    KeyError while the model is being loaded.
    """
    if isinstance(names, dict):
        try:
            keys = sorted(names, key=lambda k: int(k))
        except (TypeError, ValueError) as exc:
            raise ModelNotReadyError(
                "Checkpoint class names must use numeric keys"
            ) from exc
        return [str(names[k]) for k in keys]
    return [str(name) for name in names]


class DiseasePredictor:
    def __init__(self, model_path: str | Path | None = None):
        settings = get_settings()

        raw_path = Path(model_path or settings.YOLO_MODEL_PATH)
        self.model_path = raw_path if raw_path.is_absolute() else BACKEND_DIR / raw_path
        if not self.model_path.is_file():
            raise ModelNotReadyError(f"Trained weights not found: {self.model_path}")
        verify_model_checksum(self.model_path, settings.MODEL_SHA256)

        # Heavy import kept local so the API can boot without torch loaded.
        from ultralytics import YOLO

        self.model = YOLO(str(self.model_path))

        model_task = getattr(self.model, "task", None) or "classify"
        if model_task != "classify":
            raise ModelNotReadyError(
                f"Expected a classification checkpoint, got task={model_task!r}"
            )

        # Single source of truth for class mapping: the checkpoint's own names.
        names = getattr(self.model, "names", None) or {}
        if not names:
            raise ModelNotReadyError("Checkpoint contains no class names")
        self.class_names = _ordered_class_names(names)
        self.num_classes = len(self.class_names)

        # Image size used during training (224 for this checkpoint).
        train_args = (getattr(self.model, "ckpt", None) or {}).get("train_args") or {}
        self.image_size = int(train_args.get("imgsz") or 224)
        self.min_confidence = float(settings.YOLO_CONFIDENCE_THRESHOLD)

        self._lock = threading.Lock()
        self._warmed_up = False

        # Capture the 1280-d embedding that feeds the classifier head without
        # a second forward pass; the domain guard scores it. Inference is
        # serialised by self._lock, so a single buffer is safe.
        self._features = None
        self._feature_buffer: dict = {"features": None}
        self._feature_hook = None
        try:
            # YOLO -> ClassificationModel -> Sequential(nn.Module) -> Classify
            target = self.model.model.model[-1].linear
            self._feature_hook = target.register_forward_pre_hook(
                _feature_capture_hook(self._feature_buffer)
            )
        except (AttributeError, IndexError):
            logger.warning("Classifier embedding unavailable; feature domain signal disabled")

        logger.info(
            "Loaded trained YOLOv8 weights: %s (task=%s, classes=%d, imgsz=%d)",
            self.model_path, model_task, self.num_classes, self.image_size,
        )

    # ── preprocessing ─────────────────────────────────────────────────────
    def _preprocess(self, image_bytes: bytes) -> Image.Image:
        """Decode an upload into an RGB PIL image ready for inference."""
        try:
            # Bounded concurrency: hold a decode slot until the decoded bitmap
            # has been reduced to the 512 px inference input, so concurrent
            # full-resolution bitmaps never pile up in memory.
            with _decode_semaphore:
                with Image.open(io.BytesIO(image_bytes)) as source:
                    image_format = (source.format or "").upper()
                    if image_format and image_format not in SUPPORTED_FORMATS:
                        raise InvalidImageError(
                            f"Unsupported image format: {image_format}. "
                            f"Use {', '.join(sorted(SUPPORTED_FORMATS))}."
                        )

                    # Read the header size before any pixel decode. This rejects
                    # images above 25 MP without relying on process-global
                    # warning filters (which are not thread-safe).
                    width, height = source.size
                    if width * height > MAX_IMAGE_PIXELS:
                        raise InvalidImageError(
                            "Image is too large to analyse. "
                            "Use an image below 25 megapixels."
                        )

                    # JPEG only: decode straight to a reduced DCT scale instead
                    # of decoding 12 MP frames at full resolution (verified
                    # identical top-1 labels on upscaled dataset images).
                    source.draft("RGB", (MAX_INFERENCE_EDGE, MAX_INFERENCE_EDGE))
                    image = ImageOps.exif_transpose(source).convert("RGB")

                if max(image.size) > MAX_INFERENCE_EDGE:
                    image.thumbnail((MAX_INFERENCE_EDGE, MAX_INFERENCE_EDGE), Image.BILINEAR)

                return image
        except InvalidImageError:
            raise
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise InvalidImageError("File is not a readable image") from exc

    # ── inference ─────────────────────────────────────────────────────────
    def predict(self, image_bytes: bytes) -> dict:
        preprocess_start = time.perf_counter()
        image = self._preprocess(image_bytes)
        preprocess_ms = round((time.perf_counter() - preprocess_start) * 1000, 2)

        # Validation is mandatory: without it an unverified image must not
        # receive a diagnosis, so a missing gate aborts the scan (503).
        guard = _get_guard()

        # Cheap quality floor before paying for two forward passes.
        variance = guard.blur_variance(image)
        if variance < guard.blur_threshold:
            raise UnsupportedImageError(
                "Unsupported image: the photo is too blurry or has too "
                "little detail to analyse. Upload a sharp, close-up photo "
                "of a single leaf."
            )

        inference_start = time.perf_counter()
        # ── Pass 1: full-image TTA ──────────────────────────────────────
        # Original + horizontal flip + vertical flip; label-preserving for
        # leaf images and smooths borderline calls where lighting/pose
        # splits the softmax mass across same-crop diseases.
        variants = [
            image,
            image.transpose(Image.FLIP_LEFT_RIGHT),
            image.transpose(Image.FLIP_TOP_BOTTOM),
        ]
        with self._lock:
            # Clear the previous call's embedding first: if the hook does not
            # fire for this batch, a stale vector must never validate the image.
            self._features = None
            buffer = getattr(self, "_feature_buffer", None)
            if buffer is not None:
                buffer["features"] = None
            full_results = self.model.predict(
                source=variants, imgsz=self.image_size, verbose=False,
            )
            # The pre-hook fires once per image in the batch; keep the mean
            # embedding so the domain guard always sees one 1280-d vector.
            captured = buffer.get("features") if buffer is not None else None
            if captured is not None:
                feat = captured.detach().float()
                if feat.dim() > 1:
                    feat = feat.mean(dim=0)
                features = feat.numpy().reshape(-1)
                self._features = captured
            else:
                features = None
        inference_ms = round((time.perf_counter() - inference_start) * 1000, 2)

        if features is None:
            raise DomainGuardUnavailableError(
                "Classifier embedding unavailable; the image cannot be validated"
            )

        decision = guard.evaluate(image, features)
        if not decision.supported:
            raise UnsupportedImageError(decision.reason or "Unsupported image")

        # ── Pass 2: multi-crop tiles ────────────────────────────────────
        # Wide/field photos can bury a small leaf inside background. Four
        # overlapping ~60% tiles (each with an hflip pair) let the model see
        # leaf-sized regions; small close-ups skip tiling entirely.
        tiles = _crop_tiles(image)
        tile_results = []
        if tiles:
            tile_sources = []
            for tile in tiles:
                tile_sources.extend([tile, tile.transpose(Image.FLIP_LEFT_RIGHT)])
            with self._lock:
                tile_results = self.model.predict(
                    source=tile_sources, imgsz=self.image_size, verbose=False,
                )
            inference_ms = round(
                (time.perf_counter() - inference_start) * 1000, 2
            )

        # ── Aggregate probability vectors ───────────────────────────────
        # Full-image views and tile views each get half the weight, so a
        # detail found in one tile can compete with the whole-frame call
        # without a single zoomed crop dominating the result.
        full_vecs = _prob_vectors(full_results)
        if not full_vecs:
            raise ModelNotReadyError("Checkpoint returned no classification output")
        full_avg = np.mean(full_vecs, axis=0)

        tile_vecs = _prob_vectors(tile_results)
        if tile_vecs:
            avg_probs = 0.5 * full_avg + 0.5 * np.mean(tile_vecs, axis=0)
        else:
            avg_probs = full_avg
        order = np.argsort(-avg_probs)

        top_idx = int(order[0])
        confidence = float(avg_probs[top_idx])
        class_name = self.class_names[top_idx] if 0 <= top_idx < self.num_classes \
            else f"class_{top_idx}"

        top_k = [
            {
                "class_name": self.class_names[int(i)],
                "confidence": round(float(avg_probs[int(i)]) * 100, 2),
                **_parse_class_name(self.class_names[int(i)]),
            }
            for i in order[:5]
        ]

        # Crop-level aggregation: sum the averaged probabilities of every class
        # belonging to each crop. The reported crop is the argmax marginal, so
        # split votes across one crop's diseases still count toward that crop.
        crop_totals: dict[str, float] = {}
        for i, name in enumerate(self.class_names):
            crop_key = name.split("___", 1)[0]
            crop_totals[crop_key] = crop_totals.get(crop_key, 0.0) + float(avg_probs[i])
        best_crop_key = max(crop_totals, key=crop_totals.get)
        crop_confidence = round(crop_totals[best_crop_key] * 100, 2)

        detected = confidence >= self.min_confidence

        # Confidence banding: lets the UI soften its tone on borderline calls
        # without changing the pass/fail contract (detected stays threshold-
        # based). "low" always coincides with detected=False.
        if confidence >= 0.80:
            confidence_level = "high"
        elif detected:
            confidence_level = "medium"
        else:
            confidence_level = "low"

        if detected:
            parsed = _parse_class_name(class_name)
            crop, disease = parsed["crop"], parsed["disease"]
            is_healthy = "healthy" in disease.lower()
            category = get_category(class_name)
            # Reference text exists only for a class the model actually
            # predicted; an abstained result carries no disease content.
            disease_info = get_disease_info(class_name)
        else:
            # Never invent a disease for an image the model is unsure about.
            crop, disease = "unknown", "No confident detection"
            is_healthy = False
            category = get_category(None)
            disease_info = None

        return {
            "detected": detected,
            "disease": disease,
            "crop": crop,
            "category": category,
            "confidence": round(confidence * 100, 2),
            "is_healthy": is_healthy,
            "class_name": class_name,
            "class_index": top_idx,
            "top_k": top_k,
            "supported": True,
            "disease_info": disease_info,
            "model_name": MODEL_NAME,
            "model_file": self.model_path.name,
            "num_classes": self.num_classes,
            "confidence_threshold": round(self.min_confidence * 100, 2),
            # TTA + multi-crop diagnostics (extra keys; UI ignores them).
            "tta": "hflip/vflip+multicrop-avg",
            "num_crops": len(tiles),
            "crop_confidence": crop_confidence,
            "confidence_level": confidence_level,
            "user_tip": (
                None if detected else
                "Confidence is low — try a closer, well-lit photo of a "
                "single leaf."
            ),
            # None when the style signal alone accepted the image and the
            # ImageNet pass was skipped (see DomainGuard.evaluate).
            "plant_score": (
                round(decision.plant_score, 4)
                if decision and decision.plant_score is not None
                else None
            ),
            "style_similarity": round(decision.style_similarity, 4) if decision else None,
            "preprocess_time_ms": preprocess_ms,
            "inference_time_ms": inference_ms,
        }

    def warm_up(self) -> None:
        """Run one dummy inference so the first real request is not slow."""
        if self._warmed_up:
            return
        # A guard failure is logged here but still blocks scans at request
        # time; warm-up itself must not take the whole service down.
        try:
            _get_guard().warm_up()
        except Exception:
            logger.exception("Plant-domain gate unavailable at start-up")
        try:
            import numpy as np

            blank = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
            with self._lock:
                self.model.predict(source=blank, imgsz=self.image_size, verbose=False)
            self._warmed_up = True
            logger.info("YOLOv8 inference pipeline warmed up")
        except Exception:  # non-fatal: the first request just pays the cost
            logger.exception("YOLOv8 warm-up failed")


def _prob_vectors(results) -> list[np.ndarray]:
    """Extract one softmax vector per result, dropping empty outputs."""
    vecs = []
    for r in results or []:
        p = getattr(r, "probs", None)
        data = getattr(p, "data", None) if p is not None else None
        if data is not None:
            vecs.append(data.detach().cpu().numpy().reshape(-1))
    return vecs


def _crop_tiles(image: Image.Image) -> list[Image.Image]:
    """Four overlapping ~60% tiles for multi-crop inference.

    Returns [] for small close-ups where tiling would only produce
    duplicate leaf fragments and double the latency for nothing.
    """
    w, h = image.size
    if min(w, h) < 320:
        return []
    tw, th = int(w * 0.6), int(h * 0.6)
    xs = sorted({0, w - tw})
    ys = sorted({0, h - th})
    return [
        image.crop((x, y, x + tw, y + th))
        for y in ys for x in xs
    ]


def _parse_class_name(full_name: str) -> dict:
    """Split a PlantVillage class name (Crop___Disease) into readable parts."""
    parts = full_name.split("___")
    if len(parts) == 2:
        return {
            "crop": parts[0].replace("_", " ").strip(),
            "disease": parts[1].replace("_", " ").strip(),
        }
    return {"crop": "Unknown", "disease": full_name.replace("_", " ").strip()}


_guard_unavailable = False


def _get_guard():
    """Domain guard singleton; raises when validation cannot be performed.

    Failing closed is deliberate: an unvalidated image must never be handed a
    disease label, so callers surface a service-unavailable error instead.
    """
    global _guard_unavailable
    if _guard_unavailable:
        raise DomainGuardUnavailableError("Plant-domain gate could not be loaded")
    try:
        from app.services.domain_guard import get_guard

        return get_guard()
    except Exception as exc:
        _guard_unavailable = True
        logger.exception(
            "Plant-domain gate unavailable - refusing to analyse images"
        )
        raise DomainGuardUnavailableError("Plant-domain gate could not be loaded") from exc


_predictor: DiseasePredictor | None = None
_predictor_lock = threading.Lock()


def get_predictor() -> DiseasePredictor:
    """Process-wide singleton: the weights are loaded once and kept in memory."""
    global _predictor
    if _predictor is None:
        with _predictor_lock:
            if _predictor is None:
                _predictor = DiseasePredictor()
    return _predictor
