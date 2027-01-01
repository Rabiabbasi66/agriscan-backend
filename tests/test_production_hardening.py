"""Production-hardening tests: Sentry scrubber, /health/ready, request id."""
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.observability import scrub_sentry_event


# ---------- Sentry scrubber ----------

def _sentry_event():
    return {
        "request": {
            "url": "https://api.example.com/api/v1/auth/reset-password",
            "method": "POST",
            "headers": {
                "authorization": "Bearer secret-jwt",
                "cookie": "session=abc",
                "content-type": "application/json",
                "x-request-id": "req-1",
            },
            "data": {"token": "raw-reset-token", "new_password": "NewPass@123"},
            "cookies": {"session": "abc"},
        },
        "extra": {
            "password": "hunter2",
            "api_key": "sk-live",
            "attempt": 3,
        },
        "contexts": {"chat": {"message": "what pesticide should I use?", "lang": "en"}},
        "breadcrumbs": {"values": [
            {"category": "httplib", "message": "POST /chat", "data": {"authorization": "Bearer x"}},
        ]},
        "user": {"id": "u1", "email": "farmer@example.com", "ip_address": "1.2.3.4"},
    }


def test_scrubber_removes_credentials_bodies_and_chat_text():
    event = scrub_sentry_event(_sentry_event(), {})

    headers = event["request"]["headers"]
    assert headers["authorization"] == "[Filtered]"
    assert headers["cookie"] == "[Filtered]"
    assert headers["content-type"] == "application/json"  # harmless headers stay
    assert "data" not in event["request"]
    assert "cookies" not in event["request"]

    assert event["extra"]["password"] == "[Filtered]"
    assert event["extra"]["api_key"] == "[Filtered]"
    assert event["extra"]["attempt"] == 3

    assert event["contexts"]["chat"]["message"] == "[Filtered]"
    assert event["contexts"]["chat"]["lang"] == "en"

    crumb = event["breadcrumbs"]["values"][0]
    assert crumb["message"] == "[Filtered]"
    assert crumb["data"]["authorization"] == "[Filtered]"

    # PII: only the opaque user id survives — no email or IP.
    assert event["user"] == {"id": "u1"}


def test_scrubber_handles_events_without_request():
    assert scrub_sentry_event({"message": "plain"}, {}) == {"message": "plain"}


# ---------- /health/ready ----------

def _db_client(ok: bool):
    client = MagicMock()
    if ok:
        client.admin.command = AsyncMock(return_value={"ok": 1})
    else:
        client.admin.command = AsyncMock(side_effect=RuntimeError("down"))
    return client


def _predictor(loaded=True):
    p = MagicMock()
    p.model = object() if loaded else None
    return p


@pytest.mark.asyncio
async def test_ready_ok_when_db_and_model_up():
    with patch("app.routers.health.get_client", return_value=_db_client(True)), \
         patch("app.services.disease_predictor.get_predictor", return_value=_predictor()):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/health/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["checks"] == {"database": "connected", "model": "loaded"}


@pytest.mark.asyncio
async def test_ready_503_when_db_down():
    with patch("app.routers.health.get_client", return_value=_db_client(False)), \
         patch("app.services.disease_predictor.get_predictor", return_value=_predictor()):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/health/ready")
    assert resp.status_code == 503
    assert resp.json()["checks"]["database"] == "unreachable"


@pytest.mark.asyncio
async def test_ready_503_when_model_missing():
    with patch("app.routers.health.get_client", return_value=_db_client(True)), \
         patch("app.services.disease_predictor.get_predictor", side_effect=RuntimeError("no weights")):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/health/ready")
    assert resp.status_code == 503
    assert resp.json()["checks"]["model"] == "not_loaded"


@pytest.mark.asyncio
async def test_ready_503_when_no_db_client():
    with patch("app.routers.health.get_client", return_value=None), \
         patch("app.services.disease_predictor.get_predictor", return_value=_predictor()):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/health/ready")
    assert resp.status_code == 503


# ---------- request id logging middleware ----------

@pytest.mark.asyncio
async def test_responses_carry_request_id_header():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.headers.get("x-request-id")
