"""Tests for the production-fixes batch: CORS regex, auth hardening,
optional predict auth, PATCH /me phone conflict, farm ObjectId validation,
rate-limit pruning, and chunked upload guard."""
import hashlib
import pytest
from collections import deque
from httpx import AsyncClient, ASGITransport
from bson import ObjectId
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock
from pymongo.errors import DuplicateKeyError

from app.config import Settings, settings
from app.main import app
from app.dependencies import get_db, get_current_active_user, get_optional_current_user
from app.utils.security import hash_password, create_refresh_token, decode_refresh_token

BASE = "/api/v1/auth"


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    app.dependency_overrides.clear()


USER_ACTIVE = {"_id": ObjectId(), "email": "u@agriscan.io", "full_name": "U",
               "role": "farmer", "is_active": True, "hashed_password": hash_password("Strong@1234"),
               "created_at": datetime.utcnow()}
USER_INACTIVE = {**USER_ACTIVE, "_id": ObjectId(), "is_active": False}


async def _client():
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


def _mock_db(users_find=None, update_side_effect=None):
    db = MagicMock()
    db.users.find_one = AsyncMock(return_value=users_find)
    db.users.update_one = AsyncMock(side_effect=update_side_effect)
    db.refresh_tokens.find_one = AsyncMock(return_value=None)
    db.refresh_tokens.update_many = AsyncMock()
    return db


def test_cors_origin_regex_defaults_to_empty():
    """Safe default: no regex CORS origins unless explicitly configured."""
    assert settings.CORS_ORIGIN_REGEX == ""
    assert Settings(CORS_ORIGIN_REGEX="").CORS_ORIGIN_REGEX == ""


def test_cors_origin_regex_env_override():
    s = Settings(CORS_ORIGIN_REGEX=r"https://[a-z]+\.vercel\.app")
    assert s.CORS_ORIGIN_REGEX == r"https://[a-z]+\.vercel\.app"


# ── Fix 2: auth hardening ────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_login_rejects_inactive_user():
    db = _mock_db(users_find=USER_INACTIVE)
    app.dependency_overrides[get_db] = lambda: db
    async with await _client() as client:
        resp = await client.post(f"{BASE}/login", json={
            "email": USER_INACTIVE["email"], "password": "Strong@1234"})
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_refresh_rejects_malformed_sub():
    token = create_refresh_token(subject="not-an-objectid")
    db = _mock_db()
    app.dependency_overrides[get_db] = lambda: db
    async with await _client() as client:
        resp = await client.post(f"{BASE}/refresh-token", json={"refresh_token": token})
    assert resp.status_code == 401
    db.users.find_one.assert_not_called()  # rejected before touching DB


@pytest.mark.asyncio
async def test_refresh_rejects_inactive_user():
    token = create_refresh_token(subject=str(USER_INACTIVE["_id"]))
    payload = decode_refresh_token(token)
    db = _mock_db(users_find=USER_INACTIVE)
    db.refresh_tokens.find_one = AsyncMock(return_value={
        "_id": payload["jti"],
        "user_id": str(USER_INACTIVE["_id"]),
        "token_hash": hashlib.sha256(token.encode()).hexdigest(),
        "family_id": payload["jti"],
        "token_version": 0,
        "expires_at": datetime.now(timezone.utc) + timedelta(days=1),
        "revoked_at": None,
    })
    app.dependency_overrides[get_db] = lambda: db
    async with await _client() as client:
        resp = await client.post(f"{BASE}/refresh-token", json={"refresh_token": token})
    assert resp.status_code == 401
    db.refresh_tokens.update_many.assert_awaited()


@pytest.mark.asyncio
async def test_patch_me_duplicate_phone_returns_409():
    app.dependency_overrides[get_current_active_user] = lambda: USER_ACTIVE
    app.dependency_overrides[get_db] = lambda: _mock_db(
        update_side_effect=DuplicateKeyError("E11000 duplicate key"))
    async with await _client() as client:
        resp = await client.patch(f"{BASE}/me", json={"phone": "+10000000000"})
    assert resp.status_code == 409
    assert "phone" in resp.json()["detail"].lower()


# ── Fix 3: optional auth on /predict ─────────────────────────────────────────

@pytest.mark.asyncio
async def test_predict_invalid_token_returns_401():
    """A supplied but invalid/expired token must not silently downgrade to
    anonymous — the client believes it is authenticated."""
    async with await _client() as client:
        resp = await client.post(
            "/api/v1/predict",
            files={"file": ("x.jpg", b"\xff\xd8\xff" + b"0" * 100, "image/jpeg")},
            headers={"Authorization": "Bearer garbage-token"},
        )
    assert resp.status_code == 401


# ── Fix 5: farm ObjectId validation ──────────────────────────────────────────

@pytest.mark.asyncio
async def test_get_farm_malformed_id_returns_422():
    from fastapi import HTTPException
    from app.services.farm_service import get_farm
    db = MagicMock()
    with pytest.raises(HTTPException) as exc:
        await get_farm("not-an-objectid", str(ObjectId()), db)
    assert exc.value.status_code == 422
    db.farms.find_one.assert_not_called()


# ── Fix 6: rate-limiter pruning ──────────────────────────────────────────────

def test_ratelimit_prunes_expired_buckets():
    import time as _time
    from app.utils import ratelimit

    now = _time.monotonic()
    # Fresh bucket survives, fully-expired bucket is dropped.
    ratelimit._buckets["predict:1.2.3.4"] = deque([now - 1])
    ratelimit._windows["predict:1.2.3.4"] = 60
    ratelimit._buckets["predict:5.6.7.8"] = deque([now - 3600])
    ratelimit._windows["predict:5.6.7.8"] = 60

    ratelimit._prune_expired(now)

    assert "predict:1.2.3.4" in ratelimit._buckets
    assert "predict:5.6.7.8" not in ratelimit._buckets
    assert "predict:5.6.7.8" not in ratelimit._windows


# ── Fix 7: chunked upload guard + timezone-aware created_at ─────────────────

class _ChunkedUpload:
    """Mimics starlette UploadFile for a chunked (size unknown) body."""
    def __init__(self, data: bytes):
        self._buf = data
        self.content_type = "image/jpeg"
        self.size = None
        self.filename = "big.jpg"

    async def read(self, n: int = -1):
        if not self._buf:
            return b""
        if n is None or n < 0:
            n = len(self._buf)
        chunk, self._buf = self._buf[:n], self._buf[n:]
        return chunk


@pytest.mark.asyncio
async def test_predict_chunked_oversized_returns_413():
    """size=None (chunked) uploads must still be capped — stream at most
    MAX_UPLOAD_SIZE and reject with 413 instead of buffering forever."""
    from app.routers.predict import predict_disease
    from app.config import settings as app_settings

    original = app_settings.MAX_UPLOAD_SIZE
    app_settings.MAX_UPLOAD_SIZE = 1024
    try:
        fake = _ChunkedUpload(b"\xff\xd8\xff" + b"0" * 4096)
        with pytest.raises(Exception) as exc:
            await predict_disease(file=fake, current_user=None)
        from fastapi import HTTPException
        assert isinstance(exc.value, HTTPException)
        assert exc.value.status_code == 413
    finally:
        app_settings.MAX_UPLOAD_SIZE = original


@pytest.mark.asyncio
async def test_upload_body_limit_middleware_rejects_declared_large_body():
    from app.main import UploadBodyLimitMiddleware

    called = []

    async def inner(scope, receive, send):
        called.append(True)

    sent = []

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    middleware = UploadBodyLimitMiddleware(inner, max_body_size=100)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/predict",
        "headers": [(b"content-length", b"999999")],
    }
    await middleware(scope, receive, send)

    assert called == []
    assert sent[0]["type"] == "http.response.start"
    assert sent[0]["status"] == 413
    assert b"Image too large" in sent[1]["body"]


@pytest.mark.asyncio
async def test_upload_body_limit_middleware_rejects_streamed_large_body():
    from app.main import UploadBodyLimitMiddleware

    async def inner(scope, receive, send):
        while True:
            message = await receive()
            if not message.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    chunks = [
        {"type": "http.request", "body": b"x" * 60, "more_body": True},
        {"type": "http.request", "body": b"x" * 60, "more_body": False},
    ]

    async def receive():
        return chunks.pop(0) if chunks else {"type": "http.request", "body": b"", "more_body": False}

    sent = []

    async def send(message):
        sent.append(message)

    middleware = UploadBodyLimitMiddleware(inner, max_body_size=100)
    scope = {"type": "http", "method": "POST", "path": "/api/v1/predict", "headers": []}
    await middleware(scope, receive, send)

    assert sent[0]["status"] == 413
    assert b"Image too large" in sent[1]["body"]


@pytest.mark.asyncio
async def test_predict_created_at_is_timezone_aware():
    """created_at stored by /predict must be timezone-aware UTC."""
    import inspect
    from app.routers import predict as predict_mod
    src = inspect.getsource(predict_mod)
    assert "datetime.now(timezone.utc)" in src
    assert "datetime.utcnow()" not in src
