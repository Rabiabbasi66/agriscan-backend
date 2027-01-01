"""Password reset (forgot / reset) endpoint tests.

The SMTP sender is always mocked — no real email is ever sent.
"""
import hashlib
import re
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
from bson import ObjectId
from httpx import ASGITransport, AsyncClient

from app.config import settings
from app.dependencies import get_db
from app.main import app
from app.services import email_service
from app.utils.security import hash_password

BASE = "/api/v1/auth"
FORGOT_MSG = "If this email is registered, a reset link has been sent"


def _user(email="farmer@agriscan.io", password="OldPass@123"):
    return {
        "_id": ObjectId(),
        "email": email,
        "hashed_password": hash_password(password),
        "full_name": "Test Farmer",
        "role": "farmer",
        "is_active": True,
        "token_version": 0,
        "created_at": datetime.now(timezone.utc),
    }


def _reset_record(user, token="raw-token-abc", *, used=False, expired=False):
    now = datetime.now(timezone.utc)
    ttl = timedelta(minutes=settings.RESET_TOKEN_TTL_MINUTES)
    return {
        "_id": ObjectId(),
        "user_id": str(user["_id"]),
        "token_hash": hashlib.sha256(token.encode()).hexdigest(),
        "expires_at": now - ttl if expired else now + ttl,
        "used": used,
        "created_at": now,
    }


def _make_db(user=None, reset_records=None):
    """AsyncMock DB wired so users.find_one dispatches on the filter."""
    db = AsyncMock()
    resets = list(reset_records or [])

    async def users_find_one(filt):
        if "_id" in filt:
            return user if user and filt["_id"] == user["_id"] else None
        if "email" in filt:
            return user if user and filt["email"] == user["email"] else None
        return None

    db.users.find_one = AsyncMock(side_effect=users_find_one)
    db.users.insert_one = AsyncMock()
    db.users.update_one = AsyncMock()

    async def resets_find_one(filt):
        th = filt.get("token_hash")
        for r in resets:
            if r["token_hash"] == th:
                return r
        return None

    db.password_resets.find_one = AsyncMock(side_effect=resets_find_one)
    db.password_resets.insert_one = AsyncMock()

    async def resets_update_one(filt, update):
        rid = filt.get("_id")
        for r in resets:
            if r["_id"] == rid:
                r.update(update.get("$set", {}))

    db.password_resets.update_one = AsyncMock(side_effect=resets_update_one)
    db.password_resets.update_many = AsyncMock()
    db.refresh_tokens.update_many = AsyncMock()
    db.refresh_tokens.insert_one = AsyncMock()
    return db


@pytest.fixture
def sent_emails(monkeypatch):
    sent = []

    def fake_send(to_email, reset_url):
        sent.append((to_email, reset_url))
        return True

    monkeypatch.setattr(email_service, "send_password_reset_email", fake_send)
    return sent


async def _client(db):
    app.dependency_overrides[get_db] = lambda: db
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


# ---------- forgot-password ----------

@pytest.mark.asyncio
async def test_forgot_unknown_email_generic_response(sent_emails):
    db = _make_db(user=None)
    async with await _client(db) as client:
        resp = await client.post(f"{BASE}/forgot-password", json={"email": "nobody@x.io"})
    assert resp.status_code == 200
    assert resp.json() == {"success": True, "message": FORGOT_MSG}
    db.password_resets.insert_one.assert_not_called()
    assert sent_emails == []


@pytest.mark.asyncio
async def test_forgot_known_email_same_response_and_email_sent(sent_emails):
    user = _user()
    db = _make_db(user=user)
    async with await _client(db) as client:
        resp = await client.post(f"{BASE}/forgot-password", json={"email": user["email"]})
    assert resp.status_code == 200
    assert resp.json() == {"success": True, "message": FORGOT_MSG}

    db.password_resets.insert_one.assert_awaited_once()
    doc = db.password_resets.insert_one.call_args[0][0]
    assert doc["user_id"] == str(user["_id"])
    assert doc["used"] is False
    assert doc["expires_at"] > datetime.now(timezone.utc)

    assert len(sent_emails) == 1
    to_email, url = sent_emails[0]
    assert to_email == user["email"]
    assert "/reset-password?token=" in url


@pytest.mark.asyncio
async def test_token_stored_hashed_only(sent_emails):
    user = _user()
    db = _make_db(user=user)
    async with await _client(db) as client:
        await client.post(f"{BASE}/forgot-password", json={"email": user["email"]})

    token = sent_emails[0][1].split("token=")[1]
    doc = db.password_resets.insert_one.call_args[0][0]
    assert doc["token_hash"] == hashlib.sha256(token.encode()).hexdigest()
    assert token not in str(doc)


@pytest.mark.asyncio
async def test_second_request_invalidates_first_token(sent_emails):
    user = _user()
    db = _make_db(user=user)
    async with await _client(db) as client:
        await client.post(f"{BASE}/forgot-password", json={"email": user["email"]})
        await client.post(f"{BASE}/forgot-password", json={"email": user["email"]})

    # update_many marks every older unused token used before insert_one.
    db.password_resets.update_many.assert_awaited()
    call_order = [c[0] for c in db.mock_calls]
    assert call_order.index("password_resets.update_many") < call_order.index(
        "password_resets.insert_one"
    )
    assert db.password_resets.insert_one.await_count == 2
    assert len(sent_emails) == 2


@pytest.mark.asyncio
async def test_forgot_password_email_rate_limit():
    db = _make_db(user=None)
    async with await _client(db) as client:
        for _ in range(settings.FORGOT_PASSWORD_EMAIL_LIMIT):
            resp = await client.post(f"{BASE}/forgot-password", json={"email": "rl@x.io"})
            assert resp.status_code == 200
        resp = await client.post(f"{BASE}/forgot-password", json={"email": "rl@x.io"})
        assert resp.status_code == 429


# ---------- reset-password ----------

@pytest.mark.asyncio
async def test_reset_invalid_token_rejected():
    db = _make_db(user=_user(), reset_records=[])
    async with await _client(db) as client:
        resp = await client.post(f"{BASE}/reset-password", json={
            "token": "no-such-token",
            "new_password": "NewPass@123",
        })
    assert resp.status_code == 400
    db.users.update_one.assert_not_called()


@pytest.mark.asyncio
async def test_reset_expired_token_rejected():
    user = _user()
    rec = _reset_record(user, expired=True)
    db = _make_db(user=user, reset_records=[rec])
    async with await _client(db) as client:
        resp = await client.post(f"{BASE}/reset-password", json={
            "token": "raw-token-abc",
            "new_password": "NewPass@123",
        })
    assert resp.status_code == 400
    db.users.update_one.assert_not_called()


@pytest.mark.asyncio
async def test_reset_used_token_rejected():
    user = _user()
    rec = _reset_record(user, used=True)
    db = _make_db(user=user, reset_records=[rec])
    async with await _client(db) as client:
        resp = await client.post(f"{BASE}/reset-password", json={
            "token": "raw-token-abc",
            "new_password": "NewPass@123",
        })
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_reset_weak_password_rejected():
    user = _user()
    rec = _reset_record(user)
    db = _make_db(user=user, reset_records=[rec])
    async with await _client(db) as client:
        resp = await client.post(f"{BASE}/reset-password", json={
            "token": "raw-token-abc",
            "new_password": "weak",
        })
    assert resp.status_code == 422
    db.users.update_one.assert_not_called()


@pytest.mark.asyncio
async def test_reset_success_revokes_sessions_and_login_flow():
    user = _user()
    rec = _reset_record(user)
    db = _make_db(user=user, reset_records=[rec])

    new_password = "BrandNew@456"
    async with await _client(db) as client:
        resp = await client.post(f"{BASE}/reset-password", json={
            "token": "raw-token-abc",
            "new_password": new_password,
        })
        assert resp.status_code == 200

    # Password updated + token_version bumped.
    db.users.update_one.assert_awaited_once()
    update = db.users.update_one.call_args[0][1]
    assert "$inc" in update and update["$inc"]["token_version"] == 1
    assert "$set" in update and "hashed_password" in update["$set"]

    # All refresh-token chains revoked.
    db.refresh_tokens.update_many.assert_awaited_once()

    # Token marked used.
    db.password_resets.update_one.assert_awaited_once()
    mark_used = db.password_resets.update_one.call_args[0][1]
    assert mark_used["$set"]["used"] is True

    # Token cannot be replayed.
    async with await _client(db) as client:
        resp2 = await client.post(f"{BASE}/reset-password", json={
            "token": "raw-token-abc",
            "new_password": "Another@789",
        })
        assert resp2.status_code == 400

    # Login works with the NEW password and fails with the OLD one — simulate
    # the stored hash having been replaced by the value we just wrote.
    stored_hash = update["$set"]["hashed_password"]
    updated_user = dict(user)
    updated_user["hashed_password"] = stored_hash
    updated_user["token_version"] = 1

    async def find_one(filt):
        if "_id" in filt:
            return updated_user if filt["_id"] == updated_user["_id"] else None
        if "email" in filt:
            return updated_user if filt["email"] == updated_user["email"] else None
        return None

    db.users.find_one = AsyncMock(side_effect=find_one)
    db.refresh_tokens.insert_one = AsyncMock()
    async with await _client(db) as client:
        ok = await client.post(f"{BASE}/login", json={
            "email": user["email"], "password": new_password,
        })
        assert ok.status_code == 200
        bad = await client.post(f"{BASE}/login", json={
            "email": user["email"], "password": "OldPass@123",
        })
        assert bad.status_code == 401


@pytest.mark.asyncio
async def test_reset_password_rate_limit():
    db = _make_db(user=_user(), reset_records=[])
    async with await _client(db) as client:
        for _ in range(settings.RESET_PASSWORD_RATE_LIMIT):
            resp = await client.post(f"{BASE}/reset-password", json={
                "token": "x" * 20, "new_password": "NewPass@123",
            })
            assert resp.status_code == 400
        resp = await client.post(f"{BASE}/reset-password", json={
            "token": "x" * 20, "new_password": "NewPass@123",
        })
        assert resp.status_code == 429
