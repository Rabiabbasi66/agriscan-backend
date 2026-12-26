"""Refresh-token security tests (M8): rotation, replay protection, logout,
password-change invalidation, token-version handling for existing users, and
trusted-proxy rate-limit keying.

Uses a small in-memory fake MongoDB so no real database is touched.
"""
import hashlib
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import jwt
import pytest
from bson import ObjectId
from httpx import ASGITransport, AsyncClient
from starlette.requests import Request

from app.main import app
from app.config import Settings, get_settings, settings
from app.database import db as db_module
from app.utils import ratelimit, security

BASE = "/api/v1/auth"
PASSWORD = "Strong@1234"
NEW_PASSWORD = "NewStrong@1234"
HASHED_PASSWORD = security.hash_password(PASSWORD)


class FakeCollection:
    def __init__(self):
        self.docs = {}

    @staticmethod
    def _matches(doc, query):
        return all(doc.get(k) == v for k, v in query.items())

    @staticmethod
    def _apply(doc, update):
        for key, value in update.get("$set", {}).items():
            doc[key] = deepcopy(value)
        for key, value in update.get("$inc", {}).items():
            doc[key] = doc.get(key, 0) + value

    async def find_one(self, query):
        if "_id" in query:
            doc = self.docs.get(query["_id"])
            return deepcopy(doc) if doc is not None and self._matches(doc, query) else None
        for doc in self.docs.values():
            if self._matches(doc, query):
                return deepcopy(doc)
        return None

    async def insert_one(self, doc):
        stored = deepcopy(doc)
        self.docs[stored["_id"]] = stored
        return SimpleNamespace(inserted_id=stored["_id"])

    async def update_one(self, query, update):
        for doc in self.docs.values():
            if self._matches(doc, query):
                self._apply(doc, update)
                return SimpleNamespace(modified_count=1)
        return SimpleNamespace(modified_count=0)

    async def update_many(self, query, update):
        count = 0
        for doc in self.docs.values():
            if self._matches(doc, query):
                self._apply(doc, update)
                count += 1
        return SimpleNamespace(modified_count=count)

    async def find_one_and_update(self, query, update):
        for doc in self.docs.values():
            if self._matches(doc, query):
                self._apply(doc, update)
                return deepcopy(doc)
        return None


class FakeDB:
    def __init__(self):
        self.users = FakeCollection()
        self.refresh_tokens = FakeCollection()


@pytest.fixture
def fake_db():
    fake = FakeDB()
    previous = db_module.database
    db_module.database = fake
    try:
        yield fake
    finally:
        db_module.database = previous


def seed_user(fake_db, *, with_token_version=True):
    user_id = ObjectId()
    user = {
        "_id": user_id,
        "email": "farmer@example.com",
        "hashed_password": HASHED_PASSWORD,
        "full_name": "Test Farmer",
        "role": "farmer",
        "is_active": True,
        "created_at": datetime.now(timezone.utc),
        "updated_at": datetime.now(timezone.utc),
    }
    if with_token_version:
        user["token_version"] = 0
    fake_db.users.docs[user_id] = user
    return user_id


def client():
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


async def login(http, email="farmer@example.com", password=PASSWORD):
    return await http.post(f"{BASE}/login", json={"email": email, "password": password})


@pytest.mark.asyncio
async def test_login_issues_hashed_rotating_refresh_token(fake_db):
    seed_user(fake_db)
    async with client() as http:
        resp = await login(http)
    assert resp.status_code == 200
    tokens = resp.json()
    refresh = tokens["refresh_token"]
    assert refresh
    payload = security.decode_refresh_token(refresh)
    assert payload["jti"]
    assert payload["tv"] == 0

    stored = fake_db.refresh_tokens.docs[payload["jti"]]
    assert stored["token_hash"] == hashlib.sha256(refresh.encode()).hexdigest()
    assert stored["token_hash"] != refresh
    assert stored["family_id"] == payload["jti"]
    assert stored["revoked_at"] is None


@pytest.mark.asyncio
async def test_existing_user_without_token_version_can_login_and_refresh(fake_db):
    seed_user(fake_db, with_token_version=False)
    async with client() as http:
        login_resp = await login(http)
        assert login_resp.status_code == 200
        tokens = login_resp.json()
        me = await http.get(f"{BASE}/me", headers={"Authorization": f"Bearer {tokens['access_token']}"})
        assert me.status_code == 200
        refreshed = await http.post(f"{BASE}/refresh-token", json={"refresh_token": tokens["refresh_token"]})
        assert refreshed.status_code == 200
        new_tokens = refreshed.json()
        assert new_tokens["refresh_token"] != tokens["refresh_token"]
        me2 = await http.get(f"{BASE}/me", headers={"Authorization": f"Bearer {new_tokens['access_token']}"})
        assert me2.status_code == 200


@pytest.mark.asyncio
async def test_refresh_rotates_and_replay_revokes_the_family(fake_db):
    seed_user(fake_db)
    async with client() as http:
        tokens = (await login(http)).json()
        old_refresh = tokens["refresh_token"]

        rotated = await http.post(f"{BASE}/refresh-token", json={"refresh_token": old_refresh})
        assert rotated.status_code == 200
        new_refresh = rotated.json()["refresh_token"]
        assert new_refresh != old_refresh

        old_payload = security.decode_refresh_token(old_refresh)
        new_payload = security.decode_refresh_token(new_refresh)
        old_doc = fake_db.refresh_tokens.docs[old_payload["jti"]]
        assert old_doc["revoked_at"] is not None
        assert old_doc["replaced_by"] == new_payload["jti"]
        assert new_payload["jti"] != old_payload["jti"]
        assert new_payload["jti"] not in fake_db.refresh_tokens.docs or new_payload["jti"]

        # Replaying the rotated token must fail and must also revoke the new one.
        replay = await http.post(f"{BASE}/refresh-token", json={"refresh_token": old_refresh})
        assert replay.status_code == 401
        assert fake_db.refresh_tokens.docs[new_payload["jti"]]["revoked_at"] is not None

        after_replay = await http.post(f"{BASE}/refresh-token", json={"refresh_token": new_refresh})
        assert after_replay.status_code == 401


@pytest.mark.asyncio
async def test_refresh_stores_new_token_before_consuming_old(fake_db):
    """The successor must exist in the family before the old token is
    consumed, so a losing concurrent request's family revoke also kills it."""
    seed_user(fake_db)
    events = []
    original_insert = fake_db.refresh_tokens.insert_one
    original_consume = fake_db.refresh_tokens.find_one_and_update

    async def insert_one(doc):
        events.append("insert")
        return await original_insert(doc)

    async def consume(query, update):
        events.append("consume")
        return await original_consume(query, update)

    fake_db.refresh_tokens.insert_one = insert_one
    fake_db.refresh_tokens.find_one_and_update = consume

    async with client() as http:
        tokens = (await login(http)).json()
        events.clear()
        rotated = await http.post(
            f"{BASE}/refresh-token", json={"refresh_token": tokens["refresh_token"]}
        )
    assert rotated.status_code == 200
    assert events == ["insert", "consume"]
    new_jti = security.decode_refresh_token(rotated.json()["refresh_token"])["jti"]
    assert fake_db.refresh_tokens.docs[new_jti]["revoked_at"] is None


@pytest.mark.asyncio
async def test_refresh_rejects_tampered_expired_and_legacy_tokens(fake_db):
    seed_user(fake_db)
    async with client() as http:
        tokens = (await login(http)).json()
        refresh = tokens["refresh_token"]

        tampered = await http.post(f"{BASE}/refresh-token", json={"refresh_token": refresh + "x"})
        assert tampered.status_code == 401

        cfg = get_settings()
        user_id = security.decode_refresh_token(refresh)["sub"]
        expired = jwt.encode(
            {
                "sub": user_id,
                "type": "refresh",
                "jti": "expired-jti",
                "tv": 0,
                "iat": datetime.now(timezone.utc) - timedelta(days=8),
                "exp": datetime.now(timezone.utc) - timedelta(days=1),
            },
            cfg.JWT_SECRET_KEY,
            algorithm="HS256",
        )
        expired_resp = await http.post(f"{BASE}/refresh-token", json={"refresh_token": expired})
        assert expired_resp.status_code == 401

        legacy = jwt.encode(
            {
                "sub": user_id,
                "type": "refresh",
                "exp": datetime.now(timezone.utc) + timedelta(hours=1),
            },
            cfg.JWT_SECRET_KEY,
            algorithm="HS256",
        )
        legacy_resp = await http.post(f"{BASE}/refresh-token", json={"refresh_token": legacy})
        assert legacy_resp.status_code == 401

        unknown = await http.post(f"{BASE}/refresh-token", json={"refresh_token": jwt.encode(
            {
                "sub": user_id,
                "type": "refresh",
                "jti": "never-issued",
                "tv": 0,
                "exp": datetime.now(timezone.utc) + timedelta(hours=1),
            },
            cfg.JWT_SECRET_KEY,
            algorithm="HS256",
        )})
        assert unknown.status_code == 401


@pytest.mark.asyncio
async def test_logout_revokes_refresh_tokens_and_is_idempotent(fake_db):
    seed_user(fake_db)
    async with client() as http:
        tokens = (await login(http)).json()
        refresh = tokens["refresh_token"]

        out = await http.post(f"{BASE}/logout", json={"refresh_token": refresh})
        assert out.status_code == 200
        assert out.json()["success"] is True

        again = await http.post(f"{BASE}/logout", json={"refresh_token": refresh})
        assert again.status_code == 200

        reused = await http.post(f"{BASE}/refresh-token", json={"refresh_token": refresh})
        assert reused.status_code == 401


@pytest.mark.asyncio
async def test_change_password_invalidates_old_access_and_refresh_tokens(fake_db):
    user_id = seed_user(fake_db)
    async with client() as http:
        tokens = (await login(http)).json()
        headers = {"Authorization": f"Bearer {tokens['access_token']}"}

        changed = await http.post(
            f"{BASE}/change-password",
            headers=headers,
            json={"old_password": PASSWORD, "new_password": NEW_PASSWORD},
        )
        assert changed.status_code == 200
        assert fake_db.users.docs[user_id]["token_version"] == 1

        me_old = await http.get(f"{BASE}/me", headers=headers)
        assert me_old.status_code == 401

        refresh_old = await http.post(f"{BASE}/refresh-token", json={"refresh_token": tokens["refresh_token"]})
        assert refresh_old.status_code == 401

        old_login = await login(http, password=PASSWORD)
        assert old_login.status_code == 401

        new_login = await login(http, password=NEW_PASSWORD)
        assert new_login.status_code == 200
        new_tokens = new_login.json()
        me_new = await http.get(
            f"{BASE}/me",
            headers={"Authorization": f"Bearer {new_tokens['access_token']}"},
        )
        assert me_new.status_code == 200


@pytest.mark.asyncio
async def test_inactive_user_cannot_refresh(fake_db):
    user_id = seed_user(fake_db)
    async with client() as http:
        tokens = (await login(http)).json()
        fake_db.users.docs[user_id]["is_active"] = False
        resp = await http.post(f"{BASE}/refresh-token", json={"refresh_token": tokens["refresh_token"]})
        assert resp.status_code == 401


@pytest.mark.asyncio
async def test_access_token_with_old_version_rejected_after_bump(fake_db):
    user_id = seed_user(fake_db)
    token = security.create_access_token(str(user_id), token_version=0)
    fake_db.users.docs[user_id]["token_version"] = 1
    async with client() as http:
        resp = await http.get(f"{BASE}/me", headers={"Authorization": f"Bearer {token}"})
    assert resp.status_code == 401
    assert resp.headers.get("www-authenticate") == "Bearer"


# ---------- Trusted proxy / rate-limit keying (H4) ----------

def make_request(peer="10.0.0.1", forwarded=None):
    headers = []
    if forwarded is not None:
        headers.append((b"x-forwarded-for", forwarded.encode()))
    return Request({
        "type": "http",
        "method": "GET",
        "path": "/",
        "headers": headers,
        "client": (peer, 1234),
        "server": ("test", 80),
    })


def test_forwarded_header_ignored_by_default(monkeypatch):
    monkeypatch.setattr(settings, "TRUSTED_PROXY_HOPS", 0)
    req = make_request(peer="10.0.0.1", forwarded="203.0.113.9")
    assert ratelimit._client_ip(req) == "10.0.0.1"


def test_trusted_proxy_uses_entry_appended_by_last_proxy(monkeypatch):
    monkeypatch.setattr(settings, "TRUSTED_PROXY_HOPS", 1)
    # Left-most values can be supplied by the client; only the right-most one
    # was appended by the single trusted proxy.
    req = make_request(peer="10.0.0.1", forwarded="1.2.3.4, 203.0.113.9")
    assert ratelimit._client_ip(req) == "203.0.113.9"

    monkeypatch.setattr(settings, "TRUSTED_PROXY_HOPS", 2)
    req2 = make_request(peer="10.0.0.1", forwarded="1.2.3.4, 203.0.113.9, 10.0.0.5")
    assert ratelimit._client_ip(req2) == "203.0.113.9"


def test_trusted_proxy_rejects_invalid_or_short_forwarded_headers(monkeypatch):
    monkeypatch.setattr(settings, "TRUSTED_PROXY_HOPS", 1)
    assert ratelimit._client_ip(make_request(forwarded="not-an-ip")) == "10.0.0.1"
    assert ratelimit._client_ip(make_request(forwarded=None)) == "10.0.0.1"

    monkeypatch.setattr(settings, "TRUSTED_PROXY_HOPS", 2)
    assert ratelimit._client_ip(make_request(forwarded="203.0.113.9")) == "10.0.0.1"


def test_rate_limit_uses_forwarded_client_only_when_trusted(monkeypatch):
    monkeypatch.setattr(settings, "TRUSTED_PROXY_HOPS", 1)
    req_a = make_request(peer="10.0.0.1", forwarded="203.0.113.9")
    req_b = make_request(peer="10.0.0.1", forwarded="203.0.113.10")
    ratelimit._buckets.clear()
    ratelimit._windows.clear()
    ratelimit.check_rate_limit(req_a, limit=1, window_seconds=60, scope="test")
    with pytest.raises(Exception) as exc:
        ratelimit.check_rate_limit(req_a, limit=1, window_seconds=60, scope="test")
    assert exc.value.status_code == 429
    # Different real client behind the same proxy has its own bucket.
    ratelimit.check_rate_limit(req_b, limit=1, window_seconds=60, scope="test")


def test_rate_limits_are_configurable():
    custom = Settings(
        LOGIN_RATE_LIMIT=3,
        REFRESH_RATE_LIMIT=7,
        RATE_LIMIT_WINDOW_SECONDS=120,
        TRUSTED_PROXY_HOPS=1,
        _env_file=None,
    )
    assert custom.LOGIN_RATE_LIMIT == 3
    assert custom.REFRESH_RATE_LIMIT == 7
    assert custom.RATE_LIMIT_WINDOW_SECONDS == 120
    assert custom.TRUSTED_PROXY_HOPS == 1
