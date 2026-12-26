"""Phase 3 backend-reliability regression tests.

Covers: thread-safe rate limiting, database connect cleanup and timeouts,
bounded health ping, image decode memory limits, stale embedding reuse,
checkpoint class-name ordering, input bounds, and event-loop-safe bcrypt.
"""
import asyncio
import io
import threading
import time as _time
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from bson import ObjectId
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient
from PIL import Image
from pydantic import ValidationError
from starlette.requests import Request

from app.database import Database
from app.services.disease_predictor import (
    DomainGuardUnavailableError,
    DiseasePredictor,
    ModelNotReadyError,
    _ordered_class_names,
)
from app.utils import ratelimit


def _request(ip: str = "203.0.113.7") -> Request:
    return Request({
        "type": "http",
        "method": "POST",
        "path": "/",
        "headers": [],
        "query_string": b"",
        "client": (ip, 12345),
        "server": ("test", 80),
    })


# ── Rate limiter concurrency ─────────────────────────────────────────────

def test_rate_limit_sweep_is_safe_with_concurrent_inserts():
    errors = []

    def worker(base):
        for i in range(70):
            req = _request(f"10.0.{base}.{i % 50}")
            try:
                ratelimit.check_rate_limit(
                    req, limit=1000, window_seconds=60, scope="concurrent"
                )
            except Exception as exc:  # noqa: BLE001 - test records any failure
                errors.append(exc)

    threads = [threading.Thread(target=worker, args=(b,)) for b in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert all(not t.is_alive() for t in threads)
    assert errors == []


def test_rate_limit_enforces_limit_with_concurrent_requests():
    outcomes = []
    lock = threading.Lock()
    barrier = threading.Barrier(20)

    def hit():
        req = _request("203.0.113.7")
        barrier.wait(timeout=5)
        try:
            ratelimit.check_rate_limit(
                req, limit=5, window_seconds=60, scope="concurrent-limit"
            )
            outcome = "ok"
        except HTTPException:
            outcome = "429"
        with lock:
            outcomes.append(outcome)

    threads = [threading.Thread(target=hit) for _ in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert outcomes.count("ok") == 5
    assert outcomes.count("429") == 15


# ── Database connection cleanup and timeouts ─────────────────────────────

def _fresh_settings(monkeypatch, **env):
    import app.config as config_module

    for key in ("MONGODB_URI", "MONGODB_DB_NAME", "MONGODB_URL", "JWT_SECRET_KEY"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return config_module.Settings(_env_file=None)


@pytest.mark.asyncio
async def test_connect_returns_false_when_client_constructor_raises(monkeypatch):
    import app.database as database_module

    settings = _fresh_settings(monkeypatch, MONGODB_URI="not-a-uri")
    monkeypatch.setattr(database_module, "get_settings", lambda: settings)

    def broken_ctor(*args, **kwargs):
        raise ValueError("bad uri")

    monkeypatch.setattr(database_module, "AsyncIOMotorClient", broken_ctor)
    assert await Database().connect() is False


@pytest.mark.asyncio
async def test_connect_sets_bounded_timeouts(monkeypatch):
    import app.database as database_module

    settings = _fresh_settings(monkeypatch, MONGODB_URI="mongodb://cfg:27017")
    monkeypatch.setattr(database_module, "get_settings", lambda: settings)

    client = MagicMock()
    client.admin.command = AsyncMock(return_value={"ok": 1})
    client.__getitem__ = MagicMock(return_value=MagicMock())

    ctor = MagicMock(return_value=client)
    monkeypatch.setattr(database_module, "AsyncIOMotorClient", ctor)
    db_obj = Database()
    db_obj.ensure_indexes = AsyncMock()
    assert await db_obj.connect() is True

    kwargs = ctor.call_args.kwargs
    assert kwargs["connectTimeoutMS"] > 0
    assert kwargs["socketTimeoutMS"] > 0
    assert kwargs["serverSelectionTimeoutMS"] > 0
    await db_obj.close()


# ── Health check timeout ─────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_health_full_ping_timeout_reports_degraded(monkeypatch):
    import app.routers.health as health_module

    async def slow_ping(*args, **kwargs):
        await asyncio.sleep(1.0)
        return {"ok": 1}

    client = MagicMock()
    client.admin.command = slow_ping
    monkeypatch.setattr(health_module, "get_client", lambda: client)
    monkeypatch.setattr(health_module, "_DB_PING_TIMEOUT_SECONDS", 0.02)

    start = _time.monotonic()
    data = await health_module.health_full()
    elapsed = _time.monotonic() - start

    assert data["status"] == "degraded"
    assert data["database"] == "unreachable"
    assert elapsed < 0.5


# ── Image decoding memory limits ─────────────────────────────────────────

def _image_bytes(size=(64, 64), fmt="PNG"):
    buffer = io.BytesIO()
    Image.new("RGB", size, (40, 120, 40)).save(buffer, format=fmt)
    return buffer.getvalue()


def test_default_pixel_limit_is_bounded():
    import app.services.disease_predictor as predictor_module

    assert predictor_module.MAX_IMAGE_PIXELS <= 25_000_000
    assert Image.MAX_IMAGE_PIXELS == predictor_module.MAX_IMAGE_PIXELS


def test_preprocess_decode_concurrency_is_bounded(monkeypatch):
    import app.services.disease_predictor as predictor_module

    data = _image_bytes()
    real_open = Image.open
    lock = threading.Lock()
    state = {"active": 0, "peak": 0}

    class _Tracked:
        def __init__(self, img):
            self._img = img

        def __enter__(self):
            self._img.__enter__()
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            # Hold the slot open so overlapping threads are visible.
            _time.sleep(0.05)
            return self._img

        def __exit__(self, *exc):
            with lock:
                state["active"] -= 1
            return self._img.__exit__(*exc)

    def tracked_open(*args, **kwargs):
        return _Tracked(real_open(*args, **kwargs))

    monkeypatch.setattr(predictor_module.Image, "open", tracked_open)

    predictor = object.__new__(DiseasePredictor)
    barrier = threading.Barrier(6)
    errors = []

    def run():
        try:
            barrier.wait(timeout=5)
            predictor._preprocess(data)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    assert all(not t.is_alive() for t in threads)
    assert errors == []
    assert 1 <= state["peak"] <= predictor_module._DECODE_CONCURRENCY


# ── Inference state isolation and class ordering ─────────────────────────

def test_predict_does_not_reuse_stale_embedding(monkeypatch):
    import app.services.disease_predictor as predictor_module

    predictor = object.__new__(DiseasePredictor)
    predictor._lock = threading.Lock()
    # Stale embedding from an earlier successful call.
    predictor._features = np.ones((1280,), dtype=np.float32)
    predictor.image_size = 224

    class _Model:
        def predict(self, **kwargs):
            # No pre-hook fires, so this call produces no new embedding.
            return []

    predictor.model = _Model()
    monkeypatch.setattr(
        DiseasePredictor,
        "_preprocess",
        lambda self, b: Image.new("RGB", (64, 64), (30, 120, 30)),
    )

    class _Guard:
        blur_threshold = 0.0

        @staticmethod
        def blur_variance(image):
            return 100.0

    monkeypatch.setattr(predictor_module, "_get_guard", lambda: _Guard())

    with pytest.raises(DomainGuardUnavailableError):
        predictor.predict(b"unused")


def test_ordered_class_names_handles_non_contiguous_keys():
    assert _ordered_class_names({0: "A", 2: "B"}) == ["A", "B"]
    assert _ordered_class_names({"0": "A", "1": "B"}) == ["A", "B"]
    assert _ordered_class_names(["A", "B"]) == ["A", "B"]
    with pytest.raises(ModelNotReadyError):
        _ordered_class_names({"x": "A"})


# ── Input bounds for PATCH endpoints ─────────────────────────────────────

def test_user_update_validates_phone_like_registration():
    from app.schemas.user import UserRegister, UserUpdate

    assert UserUpdate(phone="+10000000000").phone == "+10000000000"
    assert UserUpdate(phone=" +10000000000 ").phone == "+10000000000"
    assert UserUpdate(phone="").phone is None
    assert UserUpdate(phone="   ").phone is None
    with pytest.raises(ValidationError):
        UserUpdate(phone="not-a-phone")
    with pytest.raises(ValidationError):
        UserUpdate(phone="1" * 30)

    assert UserRegister(
        email="phonecheck@example.com",
        password="StrongPass1!",
        full_name="Phone Check",
        phone="",
    ).phone is None


def test_preprocess_reduces_large_image_to_inference_edge():
    import app.services.disease_predictor as predictor_module

    data = _image_bytes(size=(900, 700))
    predictor = object.__new__(DiseasePredictor)
    out = predictor._preprocess(data)
    assert max(out.size) <= predictor_module.MAX_INFERENCE_EDGE
    assert out.mode == "RGB"


def test_farm_update_bounds_match_create():
    from app.schemas.farm import FarmUpdate

    FarmUpdate(description="x" * 500, address="y" * 300, crop_type="z" * 60)
    with pytest.raises(ValidationError):
        FarmUpdate(description="x" * 501)
    with pytest.raises(ValidationError):
        FarmUpdate(address="y" * 301)
    with pytest.raises(ValidationError):
        FarmUpdate(crop_type="z" * 61)


# ── Event-loop responsiveness ────────────────────────────────────────────

@pytest.mark.asyncio
async def test_login_password_check_runs_off_event_loop(monkeypatch):
    import app.routers.auth as auth_module
    from app.dependencies import get_db
    from app.main import app

    def slow_verify(password, hashed):
        _time.sleep(0.25)
        return False

    monkeypatch.setattr(auth_module, "verify_password", slow_verify)
    user = {
        "_id": ObjectId(),
        "email": "u@agriscan.io",
        "hashed_password": "x",
        "role": "farmer",
        "is_active": True,
    }
    fake_db = MagicMock()
    fake_db.users.find_one = AsyncMock(return_value=user)
    app.dependency_overrides[get_db] = lambda: fake_db
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            task = asyncio.create_task(client.post(
                "/api/v1/auth/login",
                json={"email": "u@agriscan.io", "password": "Wrong@1234"},
            ))
            await asyncio.sleep(0.02)
            # If bcrypt ran on the event loop, the login would already be done.
            assert not task.done()
            resp = await task
        assert resp.status_code == 401
    finally:
        app.dependency_overrides.clear()
