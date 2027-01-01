"""Shared pytest fixtures.

Ensures a JWT secret exists before app modules are imported so settings
validation (which refuses to boot without a >=32-char secret) does not break
test collection on machines without a backend/.env file.
"""
import os
import tempfile

os.environ.setdefault(
    "JWT_SECRET_KEY",
    "test-only-jwt-secret-key-0123456789abcdef",
)
# Existing router tests exercise the domain routers; production leaves them off.
os.environ.setdefault("ENABLE_DOMAIN_ROUTERS", "true")
# Ultralytics writes settings.yaml under YOLO_CONFIG_DIR; point tests at a
# writable temp dir so collection doesn't fail on restricted Windows AppData.
os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    os.path.join(tempfile.gettempdir(), "Ultralytics-test"),
)
# Exercise the same safe checkpoint loading used by Docker/Modal/Space.
os.environ.setdefault("ULTRALYTICS_SAFE_LOAD", "1")
# The chat router refuses to run without an LLM key (503). Tests mock the
# embedding/generation calls, so any non-empty value opens the code path;
# without this, CI (no backend/.env) fails every chat test with 503.
os.environ.setdefault("LLM_API_KEY", "test-only-llm-api-key")

import pytest

from app.utils import ratelimit


@pytest.fixture(autouse=True)
def _clear_rate_limits():
    """Rate-limit buckets are process-global; reset them between tests so
    limits under test start from a clean window."""
    ratelimit._buckets.clear()
    ratelimit._windows.clear()
    yield
    ratelimit._buckets.clear()
    ratelimit._windows.clear()
