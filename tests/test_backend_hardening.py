"""Phase 3b hardening tests: public error/health exposure, dev-only static
mount, DB-down responses, and DB connection cleanup."""
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from bson import ObjectId
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pymongo.errors import PyMongoError
from starlette.requests import Request

from app.database import Database, db as db_singleton
from app.main import app, _mount_dev_static, global_exception_handler
from app.utils.security import create_access_token


@pytest.mark.asyncio
async def test_health_full_hides_system_metrics():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/health/full")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] in ("ok", "degraded")
    assert data["database"] in ("connected", "unreachable")
    assert "system" not in data


@pytest.mark.asyncio
async def test_global_exception_handler_hides_exception_details():
    request = Request({
        "type": "http",
        "method": "GET",
        "path": "/boom",
        "headers": [],
        "query_string": b"",
        "server": ("test", 80),
    })
    resp = await global_exception_handler(request, RuntimeError("secret-value"))
    body = resp.body.decode()
    assert resp.status_code == 500
    assert "Internal server error" in body
    assert "RuntimeError" not in body
    assert "secret-value" not in body
    assert '"type"' not in body


def test_test_images_mount_disabled_in_production(tmp_path: Path):
    (tmp_path / "sample.jpg").write_bytes(b"x")
    prod_app = FastAPI()
    assert _mount_dev_static(prod_app, is_production=True, directory=tmp_path) is False
    assert not any(getattr(r, "name", None) == "test_images" for r in prod_app.routes)

    dev_app = FastAPI()
    assert _mount_dev_static(dev_app, is_production=False, directory=tmp_path) is True
    assert any(getattr(r, "name", None) == "test_images" for r in dev_app.routes)

    missing = tmp_path / "missing"
    assert _mount_dev_static(FastAPI(), is_production=False, directory=missing) is False


@pytest.mark.asyncio
async def test_protected_route_returns_503_when_db_unavailable(monkeypatch):
    token = create_access_token(str(ObjectId()))
    monkeypatch.setattr(db_singleton, "database", None)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get(
            "/api/v1/predictions",
            headers={"Authorization": f"Bearer {token}"},
        )
    assert resp.status_code == 503
    assert resp.json()["detail"] == "Database unavailable"


@pytest.mark.asyncio
async def test_connect_closes_client_on_ping_failure(monkeypatch):
    import app.database as database_module
    from app.config import Settings

    settings = Settings(MONGODB_URI="mongodb://bad:27017", _env_file=None)
    monkeypatch.setattr(database_module, "get_settings", lambda: settings)
    client = MagicMock()
    client.admin.command = AsyncMock(side_effect=PyMongoError("down"))
    db_obj = Database()
    with patch.object(database_module, "AsyncIOMotorClient", return_value=client):
        assert await db_obj.connect() is False
    client.close.assert_called_once()

    client_rt = MagicMock()
    client_rt.admin.command = AsyncMock(side_effect=RuntimeError("unexpected"))
    with patch.object(database_module, "AsyncIOMotorClient", return_value=client_rt):
        with pytest.raises(RuntimeError):
            await Database().connect()
    client_rt.close.assert_called_once()
