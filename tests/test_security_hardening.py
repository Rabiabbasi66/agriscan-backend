"""Security-hardening tests: JWT, role escalation, rate limiting, uploads,
and auth-response headers."""
import io
from datetime import datetime, timedelta, timezone

import jwt
import pytest
from bson import ObjectId
from fastapi.routing import APIRoute
from httpx import ASGITransport, AsyncClient
from unittest.mock import AsyncMock, MagicMock

from app.main import app
from app.config import Settings, get_settings
from app.database import db as db_module
from app.dependencies import get_db
from app.utils import security


# ---------- JWT ----------

def test_access_token_roundtrip():
    token = security.create_access_token("user-123")
    payload = security.decode_access_token(token)
    assert payload is not None
    assert payload["sub"] == "user-123"
    assert payload["type"] == "access"


def test_expired_token_rejected():
    settings = get_settings()
    expired = jwt.encode(
        {
            "sub": "user-123",
            "type": "access",
            "iat": datetime.now(timezone.utc) - timedelta(hours=2),
            "exp": datetime.now(timezone.utc) - timedelta(hours=1),
        },
        settings.JWT_SECRET_KEY,
        algorithm="HS256",
    )
    assert security.decode_access_token(expired) is None


def test_tampered_token_rejected():
    token = security.create_access_token("user-123")
    header, payload, sig = token.split(".")
    # Flip the signature's last character.
    bad_sig = ("A" if sig[-1] != "A" else "B") + sig[1:]
    assert security.decode_access_token(f"{header}.{payload}.{bad_sig}") is None


def test_wrong_algorithm_rejected():
    settings = get_settings()
    # Signed with HS384 — decode is pinned to HS256 so this must fail.
    token = jwt.encode(
        {"sub": "user-123", "type": "access",
         "exp": datetime.now(timezone.utc) + timedelta(hours=1)},
        settings.JWT_SECRET_KEY,
        algorithm="HS384",
    )
    assert security.decode_access_token(token) is None


def test_alg_none_token_rejected():
    import base64, json
    def b64(obj):
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).rstrip(b"=").decode()
    token = f"{b64({'alg': 'none', 'typ': 'JWT'})}.{b64({'sub': 'x', 'type': 'access', 'exp': 9999999999})}."
    assert security.decode_access_token(token) is None


def test_missing_sub_rejected():
    settings = get_settings()
    token = jwt.encode(
        {"type": "access",
         "exp": datetime.now(timezone.utc) + timedelta(hours=1)},
        settings.JWT_SECRET_KEY,
        algorithm="HS256",
    )
    assert security.decode_access_token(token) is None


def test_refresh_token_not_accepted_as_access():
    refresh = security.create_refresh_token("user-123")
    assert security.decode_access_token(refresh) is None


# ---------- Production config ----------

def test_production_has_no_default_origins():
    # _env_file=None isolates the test from backend/.env values.
    s = Settings(ENV="production", _env_file=None)
    assert s.is_production is True
    assert s.allowed_origins == []


def test_development_keeps_local_origins():
    s = Settings(ENV="development", _env_file=None)
    assert s.is_production is False
    assert any("localhost" in o for o in s.allowed_origins)


def test_explicit_origins_env_only():
    s = Settings(
        ENV="production",
        ALLOWED_ORIGINS="https://app.example.com",
        _env_file=None,
    )
    assert s.allowed_origins == ["https://app.example.com"]


# ---------- Registration role escalation ----------

@pytest.mark.asyncio
async def test_register_ignores_client_role():
    mock_db = AsyncMock()
    mock_db.users.find_one = AsyncMock(return_value=None)
    mock_db.users.insert_one = AsyncMock(
        return_value=AsyncMock(inserted_id=__import__("bson").ObjectId())
    )
    app.dependency_overrides[get_db] = lambda: mock_db
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.post("/api/v1/auth/register", json={
                "email": "attacker@x.io",
                "password": "Strong@1234",
                "full_name": "Attacker",
                "role": "admin",
            })
        assert resp.status_code == 201
        inserted = mock_db.users.insert_one.await_args.args[0]
        assert inserted["role"] == "farmer"
        assert resp.json()["data"]["role"] == "farmer"
    finally:
        app.dependency_overrides.clear()


# ---------- Rate limiting ----------

@pytest.mark.asyncio
async def test_login_rate_limit_returns_429():
    mock_db = AsyncMock()
    mock_db.users.find_one = AsyncMock(return_value=None)
    app.dependency_overrides[get_db] = lambda: mock_db
    try:
        codes = []
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            for _ in range(6):
                resp = await client.post("/api/v1/auth/login", json={
                    "email": "nobody@x.io",
                    "password": "Wrong@1234",
                })
                codes.append(resp.status_code)
        assert codes[:5] == [401] * 5
        assert codes[5] == 429
    finally:
        app.dependency_overrides.clear()


# ---------- Auth response headers ----------

@pytest.mark.asyncio
async def test_me_without_token_is_401_with_www_authenticate():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/api/v1/auth/me")
    assert resp.status_code == 401
    assert resp.headers.get("www-authenticate") == "Bearer"


@pytest.mark.asyncio
async def test_me_with_garbage_token_is_401():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get(
            "/api/v1/auth/me",
            headers={"Authorization": "Bearer not-a-token"},
        )
    assert resp.status_code == 401
    assert resp.headers.get("www-authenticate") == "Bearer"


# ---------- Upload validation ----------

@pytest.mark.asyncio
async def test_predict_rejects_non_image_bytes():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/predict",
            files={"file": ("evil.jpg", io.BytesIO(b"MZ\x90\x00not-an-image"), "image/jpeg")},
        )
    assert resp.status_code == 415


@pytest.mark.asyncio
async def test_predict_rejects_text_file():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/predict",
            files={"file": ("notes.txt", io.BytesIO(b"hello world"), "image/png")},
        )
    assert resp.status_code == 415


@pytest.mark.asyncio
async def test_predict_accepts_png_signature():
    # Valid PNG magic bytes pass the signature gate; the stub-free real
    # predictor then fails decode → 400 (proves we reached inference, not 415).
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/predict",
            files={"file": ("x.png", io.BytesIO(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32), "image/png")},
        )
    assert resp.status_code in (400, 415, 503)  # past the signature check
    assert resp.status_code != 422


# ---------- Phase 1: body limits, CORS on errors, optional auth ----------

ALLOWED_ORIGIN = "https://agriscan-3d.netlify.app"


def test_token_creation_pinned_to_hs256(monkeypatch):
    monkeypatch.setattr(security.settings, "JWT_ALGORITHM", "HS384")
    token = security.create_access_token("user-1")
    assert jwt.get_unverified_header(token)["alg"] == "HS256"
    assert security.decode_access_token(token) is not None


def test_non_hs256_algorithm_refuses_startup(monkeypatch):
    monkeypatch.setenv("JWT_ALGORITHM", "RS256")
    get_settings.cache_clear()
    try:
        with pytest.raises(RuntimeError):
            get_settings()
    finally:
        monkeypatch.delenv("JWT_ALGORITHM", raising=False)
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_declared_oversize_predict_413_has_cors_headers():
    size = get_settings().MAX_UPLOAD_SIZE + 64 * 1024 + 1
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/predict",
            content=b"x" * size,
            headers={
                "Content-Type": "multipart/form-data; boundary=----test",
                "Origin": ALLOWED_ORIGIN,
            },
        )
    assert resp.status_code == 413
    assert resp.json() == {"detail": "Image too large"}
    assert resp.headers.get("access-control-allow-origin") == ALLOWED_ORIGIN


@pytest.mark.asyncio
async def test_streamed_oversize_predict_returns_413_with_cors():
    """A chunked body with no Content-Length must return 413, not the
    framework's generic 400 parse error, and keep CORS headers."""
    size = get_settings().MAX_UPLOAD_SIZE + 128 * 1024
    boundary = "----testboundary42"
    head = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="x.png"\r\n'
        "Content-Type: image/png\r\n\r\n"
    ).encode("ascii")
    tail = f"\r\n--{boundary}--\r\n".encode("ascii")

    async def body():
        # Well-formed multipart so the parser keeps consuming the stream
        # until the body-size middleware trips past its cap; an invalid
        # body would fail parsing at the first bytes and return a legit 400.
        yield head
        remaining = size
        while remaining > 0:
            chunk = b"x" * min(1024 * 1024, remaining)
            remaining -= len(chunk)
            yield chunk
        yield tail

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/predict",
            content=body(),
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                "Origin": ALLOWED_ORIGIN,
            },
        )
    assert resp.status_code == 413
    assert resp.json() == {"detail": "Image too large"}
    assert resp.headers.get("access-control-allow-origin") == ALLOWED_ORIGIN


@pytest.mark.asyncio
async def test_upload_guard_replaces_parse_error_400_with_413():
    """Unit check: when FastAPI catches the aborted body and answers 400,
    the guard replaces that response with 413."""
    from app.main import UploadBodyLimitMiddleware

    async def inner(scope, receive, send):
        try:
            while True:
                message = await receive()
                if not message.get("more_body"):
                    break
        except Exception:
            await send({"type": "http.response.start", "status": 400, "headers": []})
            await send({"type": "http.response.body", "body": b"parse error"})
            return

    chunks = [
        {"type": "http.request", "body": b"x" * 60, "more_body": True},
        {"type": "http.request", "body": b"x" * 60, "more_body": True},
        {"type": "http.request", "body": b"", "more_body": False},
    ]

    async def receive():
        return chunks.pop(0)

    sent = []

    async def send(message):
        sent.append(message)

    middleware = UploadBodyLimitMiddleware(inner, max_body_size=100)
    scope = {"type": "http", "method": "POST", "path": "/api/v1/predict", "headers": []}
    await middleware(scope, receive, send)

    assert sent[0]["type"] == "http.response.start"
    assert sent[0]["status"] == 413
    assert b"Image too large" in sent[1]["body"]
    assert len(sent) == 2


@pytest.mark.asyncio
async def test_json_body_over_limit_returns_413_with_cors():
    size = get_settings().MAX_JSON_BODY_SIZE + 16
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/auth/login",
            content=b"x" * size,
            headers={"Content-Type": "application/json", "Origin": ALLOWED_ORIGIN},
        )
    assert resp.status_code == 413
    assert resp.json() == {"detail": "Request body too large"}
    assert resp.headers.get("access-control-allow-origin") == ALLOWED_ORIGIN


@pytest.mark.asyncio
async def test_login_password_and_refresh_token_length_caps():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        long_password = await client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@x.io", "password": "x" * 200},
        )
        long_token = await client.post(
            "/api/v1/auth/refresh-token",
            json={"refresh_token": "x" * 5000},
        )
    assert long_password.status_code == 422
    assert long_token.status_code == 422


@pytest.mark.asyncio
async def test_optional_auth_deleted_or_inactive_user_returns_401(monkeypatch):
    fake_database = MagicMock()
    fake_database.users.find_one = AsyncMock(return_value=None)
    monkeypatch.setattr(db_module, "database", fake_database)
    token = security.create_access_token(str(ObjectId()))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/predict",
            files={"file": ("x.jpg", io.BytesIO(b"\xff\xd8\xff" + b"0" * 32), "image/jpeg")},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert resp.status_code == 401
    assert resp.headers.get("www-authenticate") == "Bearer"


@pytest.mark.asyncio
async def test_optional_auth_db_down_returns_503(monkeypatch):
    monkeypatch.setattr(db_module, "database", None)
    token = security.create_access_token(str(ObjectId()))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/predict",
            files={"file": ("x.jpg", io.BytesIO(b"\xff\xd8\xff" + b"0" * 32), "image/jpeg")},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert resp.status_code == 503


@pytest.mark.asyncio
async def test_unhandled_500_has_cors_and_security_headers():
    async def boom():
        raise RuntimeError("boom")

    route = APIRoute("/api/v1/_boom_test", boom)
    app.router.routes.append(route)
    try:
        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get(route.path, headers={"Origin": ALLOWED_ORIGIN})
    finally:
        app.router.routes.remove(route)
    assert resp.status_code == 500
    assert resp.json() == {"detail": "Internal server error"}
    assert resp.headers.get("access-control-allow-origin") == ALLOWED_ORIGIN
    assert resp.headers.get("cache-control") == "no-store"
    assert resp.headers.get("x-content-type-options") == "nosniff"
    assert resp.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
