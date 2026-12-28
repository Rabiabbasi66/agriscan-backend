"""Tests for the security audit fixes: IDOR ownership, filename/ObjectId
validation, security headers, hidden 422 values, audit logging and config."""
import hashlib
import io
import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from bson import ObjectId
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from starlette.websockets import WebSocketDisconnect

from app.config import Settings
from app.dependencies import get_current_active_user, get_db
from app.main import app
from app.utils import storage
from app.utils.security import (
    create_access_token,
    create_refresh_token,
    decode_refresh_token,
    hash_password,
)
from app.utils.security_headers import SECURITY_HEADERS
from app.utils.storage import sanitize_filename, upload_file_to_s3


USER_A_ID = ObjectId()
USER_B_ID = ObjectId()
FARM_A_ID = ObjectId()
FARM_B_ID = ObjectId()
FIELD_A_ID = ObjectId()
FIELD_B_ID = ObjectId()
UPLOAD_A_ID = ObjectId()
UPLOAD_B_ID = ObjectId()
JOB_B_ID = ObjectId()
RESULT_B_ID = ObjectId()

USER_A = {"_id": USER_A_ID, "email": "a@example.com", "is_active": True,
          "role": "farmer", "created_at": datetime.now(timezone.utc)}
USER_B = {"_id": USER_B_ID, "email": "b@example.com", "is_active": True,
          "role": "farmer", "created_at": datetime.now(timezone.utc)}

FIELD_B_DOC = {
    "_id": FIELD_B_ID,
    "farm_id": str(FARM_B_ID),
    "name": "B field",
    "area": 100.0,
    "crop_type": "Wheat",
    "boundary": {"type": "Polygon", "coordinates": [[[0, 0], [0, 1], [1, 1], [0, 0]]]},
    "created_at": datetime.now(timezone.utc),
    "updated_at": datetime.now(timezone.utc),
}

UPLOAD_B_DOC = {
    "_id": UPLOAD_B_ID,
    "field_id": str(FIELD_B_ID),
    "uploaded_by": str(USER_B_ID),
    "files": [],
    "status": "done",
    "source": "mobile",
    "created_at": datetime.now(timezone.utc),
    "updated_at": datetime.now(timezone.utc),
}


def _client():
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    app.dependency_overrides.clear()


def _override_user(user=USER_A):
    app.dependency_overrides[get_current_active_user] = lambda: dict(user)


# ---------- #1: owner checks on dormant routers ----------

@pytest.mark.asyncio
async def test_fields_block_user_a_from_user_b_farm_and_field():
    fake_db = MagicMock()
    # The farm belongs to B, so it is missing from A's owner-scoped query.
    fake_db.farms.find_one = AsyncMock(return_value=None)
    fake_db.fields.find_one = AsyncMock(return_value=dict(FIELD_B_DOC))
    fake_db.fields.insert_one = AsyncMock()
    fake_db.fields.update_one = AsyncMock()
    fake_db.fields.find = MagicMock()
    app.dependency_overrides[get_db] = lambda: fake_db
    _override_user(USER_A)

    async with _client() as client:
        created = await client.post("/api/v1/fields", json={
            "farm_id": str(FARM_B_ID),
            "name": "Stolen field",
            "area": 10,
            "crop_type": "Wheat",
            "boundary_coordinates": [[0, 0], [0, 1], [1, 1], [0, 0]],
        })
        listed = await client.get(f"/api/v1/fields/farm/{FARM_B_ID}")
        fetched = await client.get(f"/api/v1/fields/{FIELD_B_ID}")
        updated = await client.patch(
            f"/api/v1/fields/{FIELD_B_ID}", json={"name": "Changed"}
        )
        deleted = await client.delete(f"/api/v1/fields/{FIELD_B_ID}")

    assert [r.status_code for r in (created, listed, fetched, updated, deleted)] == [404] * 5
    assert fake_db.fields.insert_one.await_count == 0
    assert fake_db.fields.update_one.await_count == 0
    for call in fake_db.farms.find_one.await_args_list:
        query = call.args[0]
        assert query["owner_id"] == str(USER_A_ID)


@pytest.mark.asyncio
async def test_uploads_block_user_a_from_user_b_field_and_upload():
    fake_db = MagicMock()
    fake_db.fields.find_one = AsyncMock(return_value=dict(FIELD_B_DOC))
    fake_db.farms.find_one = AsyncMock(return_value=None)
    fake_db.uploads.find_one = AsyncMock(return_value=None)
    fake_db.uploads.insert_one = AsyncMock()
    fake_db.jobs.find_one = AsyncMock(return_value={"_id": JOB_B_ID})
    app.dependency_overrides[get_db] = lambda: fake_db
    _override_user(USER_A)

    async with _client() as client:
        created = await client.post(
            "/api/v1/uploads",
            files={"files": ("leaf.jpg", io.BytesIO(b"x"), "image/jpeg")},
            data={"field_id": str(FIELD_B_ID), "source": "mobile"},
        )
        fetched = await client.get(f"/api/v1/uploads/{UPLOAD_B_ID}")
        status_resp = await client.get(f"/api/v1/uploads/{UPLOAD_B_ID}/job-status")

    assert created.status_code == 404
    assert fetched.status_code == 404
    assert status_resp.status_code == 404
    assert fake_db.uploads.insert_one.await_count == 0
    assert fake_db.jobs.find_one.await_count == 0
    query = fake_db.uploads.find_one.await_args.args[0]
    assert query["_id"] == UPLOAD_B_ID
    assert query["uploaded_by"] == str(USER_A_ID)
    assert fake_db.farms.find_one.await_args.args[0]["owner_id"] == str(USER_A_ID)


@pytest.mark.asyncio
async def test_results_block_user_a_from_user_b_upload_and_field():
    fake_db = MagicMock()
    fake_db.uploads.find_one = AsyncMock(return_value=None)
    fake_db.fields.find_one = AsyncMock(return_value=dict(FIELD_B_DOC))
    fake_db.farms.find_one = AsyncMock(return_value=None)
    fake_db.analysis_results.find_one = AsyncMock(return_value={"_id": RESULT_B_ID})
    fake_db.analysis_results.find = MagicMock()
    app.dependency_overrides[get_db] = lambda: fake_db
    _override_user(USER_A)

    async with _client() as client:
        by_upload = await client.get(f"/api/v1/results/upload/{UPLOAD_B_ID}")
        history = await client.get(f"/api/v1/results/field/{FIELD_B_ID}")
        pdf = await client.get(f"/api/v1/results/report/{UPLOAD_B_ID}/pdf")

    assert by_upload.status_code == 404
    assert history.status_code == 404
    assert pdf.status_code == 404
    assert fake_db.analysis_results.find_one.await_count == 0
    fake_db.analysis_results.find.assert_not_called()
    query = fake_db.uploads.find_one.await_args_list[0].args[0]
    assert query["_id"] == UPLOAD_B_ID
    assert query["uploaded_by"] == str(USER_A_ID)
    assert fake_db.farms.find_one.await_args.args[0]["owner_id"] == str(USER_A_ID)


@pytest.mark.asyncio
async def test_dormant_routes_reject_invalid_object_ids():
    fake_db = MagicMock()
    fake_db.fields.find_one = AsyncMock()
    fake_db.farms.find_one = AsyncMock()
    fake_db.uploads.find_one = AsyncMock()
    app.dependency_overrides[get_db] = lambda: fake_db
    _override_user(USER_A)

    async with _client() as client:
        responses = [
            await client.get("/api/v1/fields/not-an-id"),
            await client.get("/api/v1/fields/farm/not-an-id"),
            await client.get("/api/v1/uploads/not-an-id"),
            await client.get("/api/v1/uploads/not-an-id/job-status"),
            await client.get("/api/v1/results/upload/not-an-id"),
            await client.get("/api/v1/results/field/not-an-id"),
            await client.get("/api/v1/results/report/not-an-id/pdf"),
        ]

    assert [r.status_code for r in responses] == [422] * len(responses)
    fake_db.fields.find_one.assert_not_awaited()
    fake_db.farms.find_one.assert_not_awaited()
    fake_db.uploads.find_one.assert_not_awaited()


@pytest.mark.asyncio
async def test_websocket_requires_auth_and_rejects_other_user_token():
    fake_db = MagicMock()
    fake_db.users.find_one = AsyncMock(return_value=dict(USER_B, token_version=0))
    app.dependency_overrides[get_db] = lambda: fake_db

    client = TestClient(app)
    with pytest.raises(WebSocketDisconnect) as no_token:
        with client.websocket_connect(f"/api/v1/notifications/ws/{USER_B_ID}"):
            pass
    assert no_token.value.code == 1008

    token_a = create_access_token(str(USER_A_ID), token_version=0)
    with pytest.raises(WebSocketDisconnect) as wrong_user:
        with client.websocket_connect(
            f"/api/v1/notifications/ws/{USER_B_ID}?token={token_a}"
        ):
            pass
    assert wrong_user.value.code == 1008


@pytest.mark.asyncio
async def test_test_push_endpoint_is_removed():
    async with _client() as client:
        resp = await client.get(f"/api/v1/notifications/test-push/{USER_B_ID}")
    assert resp.status_code == 404


def test_domain_routers_remain_off_by_default(monkeypatch):
    monkeypatch.delenv("ENABLE_DOMAIN_ROUTERS", raising=False)
    assert Settings(_env_file=None).ENABLE_DOMAIN_ROUTERS is False


# ---------- #2: filename and ObjectId sanitization ----------

@pytest.mark.parametrize(
    "raw",
    [
        "../evil.jpg",
        "..\\evil.jpg",
        "../../etc/passwd",
        "/tmp/evil.png",
        "leaf\x00name.jpg",
        "a/b\\c/leaf.jpg",
    ],
)
def test_sanitize_filename_removes_paths_and_control_chars(raw):
    safe = sanitize_filename(raw)
    assert "/" not in safe and "\\" not in safe and "\x00" not in safe
    assert ".." not in safe
    assert safe not in ("", ".", "..")


def test_upload_file_stays_inside_upload_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "UPLOAD_DIR", tmp_path)
    result = upload_file_to_s3(b"data", "../../evil.jpg", folder="uploads/images")
    path = storage.Path(result)
    assert path.parent == (tmp_path / "uploads" / "images").resolve()
    assert path.name.endswith("_evil.jpg")
    assert path.exists()
    assert not (tmp_path.parent / "evil.jpg").exists()


@pytest.mark.asyncio
async def test_upload_service_stores_sanitized_filename(tmp_path, monkeypatch):
    from app.services import upload_service
    import app.workers.tasks as tasks_module

    fake_db = MagicMock()
    fake_db.fields.find_one = AsyncMock(return_value=dict(FIELD_B_DOC))
    fake_db.farms.find_one = AsyncMock(
        return_value={"_id": FARM_B_ID, "owner_id": str(USER_A_ID)}
    )
    fake_db.uploads.insert_one = AsyncMock(
        return_value=SimpleNamespace(inserted_id=UPLOAD_A_ID)
    )
    fake_db.jobs.insert_one = AsyncMock(
        return_value=SimpleNamespace(inserted_id=JOB_B_ID)
    )
    monkeypatch.setattr(upload_service, "upload_file_to_s3", lambda *a, **k: "/tmp/x")
    monkeypatch.setattr(tasks_module, "_process_upload_inline", AsyncMock())

    class _Upload:
        filename = "../../evil.jpg"
        content_type = "image/jpeg"

        async def read(self):
            return b"x"

    result = await upload_service.create_upload(
        files=[_Upload()],
        field_id=str(FIELD_B_ID),
        source="mobile",
        notes=None,
        user_id=str(USER_A_ID),
        db=fake_db,
    )
    assert result.files[0].original_name == "evil.jpg"
    stored = fake_db.uploads.insert_one.await_args.args[0]
    assert stored["files"][0]["original_name"] == "evil.jpg"


# ---------- #4 and #7: headers and hidden 422 values ----------

def _assert_security_headers(resp):
    for name, expected in SECURITY_HEADERS.items():
        assert resp.headers.get(name) == expected


@pytest.mark.asyncio
async def test_security_headers_on_success_404_and_413():
    async with _client() as client:
        ok = await client.get("/health")
        missing = await client.get("/api/v1/does-not-exist")
        too_big = await client.post(
            "/api/v1/auth/login",
            content=b"x" * (Settings(_env_file=None).MAX_JSON_BODY_SIZE + 16),
            headers={"Content-Type": "application/json"},
        )

    assert ok.status_code == 200
    assert missing.status_code == 404
    assert too_big.status_code == 413
    for resp in (ok, missing, too_big):
        _assert_security_headers(resp)


@pytest.mark.asyncio
async def test_docs_keeps_a_cdn_friendly_csp(monkeypatch):
    if not app.docs_url:
        pytest.skip("Docs are disabled in this environment")
    async with _client() as client:
        docs = await client.get("/docs")
        schema = await client.get("/openapi.json")

    assert docs.status_code == 200
    assert schema.status_code == 200
    csp = docs.headers.get("content-security-policy", "")
    assert "cdn.jsdelivr.net" in csp
    assert "unsafe-inline" in csp
    assert "default-src 'none'" not in csp
    _assert_security_headers(schema)


@pytest.mark.asyncio
async def test_422_does_not_echo_submitted_values():
    secret = "shortSecret"
    async with _client() as client:
        resp = await client.post("/api/v1/auth/register", json={
            "email": "new@example.com",
            "password": secret,
            "full_name": "New Farmer",
        })
    assert resp.status_code == 422
    assert secret not in resp.text
    assert "input" not in resp.text
    for error in resp.json()["detail"]:
        assert set(error) == {"type", "loc", "msg"}
    _assert_security_headers(resp)


@pytest.mark.asyncio
async def test_500_error_has_all_security_headers():
    from fastapi.routing import APIRoute

    async def boom():
        raise RuntimeError("boom")

    route = APIRoute("/api/v1/_boom_headers_test", boom)
    app.router.routes.append(route)
    try:
        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get(route.path)
    finally:
        app.router.routes.remove(route)
    assert resp.status_code == 500
    _assert_security_headers(resp)


# ---------- #5: audit logging without secrets ----------

@pytest.mark.asyncio
async def test_audit_logs_register_and_login_success(caplog):
    user = {
        "_id": ObjectId(),
        "email": "audit@example.com",
        "hashed_password": hash_password("Strong@1234"),
        "full_name": "Audit User",
        "role": "farmer",
        "is_active": True,
        "token_version": 0,
        "created_at": datetime.now(timezone.utc),
    }
    fake_db = MagicMock()
    fake_db.users.find_one = AsyncMock(return_value=None)
    fake_db.users.insert_one = AsyncMock(
        return_value=SimpleNamespace(inserted_id=ObjectId())
    )
    fake_db.refresh_tokens.insert_one = AsyncMock()
    app.dependency_overrides[get_db] = lambda: fake_db

    with caplog.at_level(logging.INFO, logger="agriscan.audit"):
        async with _client() as client:
            register = await client.post("/api/v1/auth/register", json={
                "email": "new-audit@example.com",
                "password": "Strong@1234",
                "full_name": "New Audit",
            })
            fake_db.users.find_one = AsyncMock(return_value=user)
            login = await client.post("/api/v1/auth/login", json={
                "email": user["email"], "password": "Strong@1234",
            })

    assert register.status_code == 201
    assert login.status_code == 200
    text = caplog.text
    assert "event=register" in text and "outcome='success'" in text
    assert "event=login" in text and "outcome='success'" in text
    assert "Strong@1234" not in text
    assert login.json()["access_token"] not in text
    assert login.json()["refresh_token"] not in text


@pytest.mark.asyncio
async def test_audit_logs_login_failure_without_password(caplog):
    fake_db = MagicMock()
    fake_db.users.find_one = AsyncMock(return_value=None)
    app.dependency_overrides[get_db] = lambda: fake_db
    password = "WrongSecret@123"

    with caplog.at_level(logging.INFO, logger="agriscan.audit"):
        async with _client() as client:
            resp = await client.post("/api/v1/auth/login", json={
                "email": "missing@example.com", "password": password,
            })

    assert resp.status_code == 401
    assert "event=login" in caplog.text
    assert "outcome='failure'" in caplog.text
    assert password not in caplog.text


@pytest.mark.asyncio
async def test_audit_logs_logout_and_password_change(caplog):
    old_password = "OldSecret@123"
    new_password = "NewSecret@456"
    user = {
        **USER_A,
        "hashed_password": hash_password(old_password),
        "token_version": 0,
    }
    fake_db = MagicMock()
    fake_db.refresh_tokens.find_one = AsyncMock(return_value=None)
    fake_db.refresh_tokens.update_many = AsyncMock()
    fake_db.users.update_one = AsyncMock()
    app.dependency_overrides[get_db] = lambda: fake_db
    app.dependency_overrides[get_current_active_user] = lambda: user
    fake_token = "fake-refresh-token-value"

    with caplog.at_level(logging.INFO, logger="agriscan.audit"):
        async with _client() as client:
            logout = await client.post(
                "/api/v1/auth/logout", json={"refresh_token": fake_token}
            )
            changed = await client.post("/api/v1/auth/change-password", json={
                "old_password": old_password, "new_password": new_password,
            })

    assert logout.status_code == 200
    assert changed.status_code == 200
    text = caplog.text
    assert "event=logout" in text
    assert "event=password_change" in text and "outcome='success'" in text
    for secret in (fake_token, old_password, new_password):
        assert secret not in text


@pytest.mark.asyncio
async def test_audit_logs_refresh_token_replay_without_token(caplog):
    user_id = ObjectId()
    token = create_refresh_token(str(user_id), token_version=0)
    payload = decode_refresh_token(token)
    now = datetime.now(timezone.utc)
    token_doc = {
        "_id": payload["jti"],
        "user_id": str(user_id),
        "token_hash": hashlib.sha256(token.encode()).hexdigest(),
        "family_id": payload["jti"],
        "token_version": 0,
        "expires_at": now + timedelta(days=1),
        "revoked_at": now,
    }
    fake_db = MagicMock()
    fake_db.refresh_tokens.find_one = AsyncMock(return_value=token_doc)
    fake_db.refresh_tokens.update_many = AsyncMock()
    app.dependency_overrides[get_db] = lambda: fake_db

    with caplog.at_level(logging.INFO, logger="agriscan.audit"):
        async with _client() as client:
            resp = await client.post(
                "/api/v1/auth/refresh-token", json={"refresh_token": token}
            )

    assert resp.status_code == 401
    assert "event=refresh_replay" in caplog.text
    assert token not in caplog.text
