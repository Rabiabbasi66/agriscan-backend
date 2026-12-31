"""Minimal in-memory per-IP rate limiter.

A sliding-window counter keyed by client IP. Intended for the small number of
abuse-prone public endpoints (login, register, refresh, anonymous predict).

LIMITATIONS:
- State is per-process. The default Docker command runs one uvicorn worker, so
  limits are shared inside that container. With multiple containers or
  uvicorn workers each process keeps its own counters and the effective limit
  is multiplied by the number of processes. Redis is not configured for the
  current deployment, so this module stays in memory (no new service added).
- Client IP handling: X-Forwarded-For is ignored unless TRUSTED_PROXY_HOPS is
  set to the exact number of trusted proxy hops in front of the app. Then the
  entry added by the last trusted proxy is used, so a client-supplied header
  cannot spoof the address arbitrarily.
"""
import ipaddress
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

from app.config import settings

# key -> deque of monotonic timestamps inside the current window
_buckets: dict[str, deque[float]] = defaultdict(deque)
# key -> the window_seconds it was last checked with (windows can differ
# per endpoint, so pruning needs each key's own window).
_windows: dict[str, int] = {}
# FastAPI runs sync dependencies in a threadpool, so several requests can
# enter check_rate_limit at the same time. The lock protects the shared
# buckets during reads, appends and the periodic prune (RLock because the
# sweep is called from inside the locked section).
_lock = threading.RLock()
# Full-dict sweep cadence: every N check_rate_limit calls we drop buckets
# whose timestamps have all expired, so _buckets can't grow forever.
_SWEEP_EVERY = 256
_sweep_counter = 0

# NOTE: single-process only — state lives in this module, so it must NOT be
# used with multiple uvicorn workers (each worker would have its own
# buckets). Swap for Redis before scaling out.


def _client_ip(request: Request) -> str:
    # Direct peer by default. Only when the operator declares the exact number
    # of trusted proxy hops do we read X-Forwarded-For; the candidate is the
    # entry appended by the last trusted proxy (right-most minus the earlier
    # trusted hops), and it must parse as a valid IP address.
    direct = request.client.host if request.client else "unknown"
    try:
        hops = int(getattr(settings, "TRUSTED_PROXY_HOPS", 0) or 0)
    except (TypeError, ValueError):
        hops = 0
    if hops <= 0:
        return direct

    forwarded = request.headers.get("x-forwarded-for", "")
    if not forwarded or len(forwarded) > 512:
        return direct
    parts = [part.strip() for part in forwarded.split(",") if part.strip()]
    if len(parts) < hops:
        return direct
    candidate = parts[-hops]
    try:
        return str(ipaddress.ip_address(candidate))
    except ValueError:
        return direct


def check_rate_limit(
    request: Request,
    *,
    limit: int,
    window_seconds: int,
    scope: str,
) -> None:
    """Raise 429 when `scope` has seen more than `limit` hits from this IP
    within `window_seconds`."""
    key = f"{scope}:{_client_ip(request)}"
    now = time.monotonic()
    with _lock:
        _windows[key] = window_seconds
        bucket = _buckets[key]

        while bucket and now - bucket[0] > window_seconds:
            bucket.popleft()

        global _sweep_counter
        _sweep_counter += 1
        if _sweep_counter >= _SWEEP_EVERY:
            _sweep_counter = 0
            _prune_expired(now)

        if len(bucket) >= limit:
            retry_after = int(window_seconds - (now - bucket[0])) + 1
            raise HTTPException(
                status_code=429,
                detail="Too many requests. Please try again later.",
                headers={"Retry-After": str(retry_after)},
            )

        bucket.append(now)


def check_user_rate_limit(
    user_id: str,
    *,
    limit: int,
    window_seconds: int,
    scope: str,
) -> None:
    """Raise 429 when this authenticated user has seen more than `limit` hits
    for `scope` within `window_seconds`. Same in-process sliding window as
    check_rate_limit, keyed by account instead of client IP."""
    key = f"{scope}:user:{user_id}"
    now = time.monotonic()
    with _lock:
        _windows[key] = window_seconds
        bucket = _buckets[key]

        while bucket and now - bucket[0] > window_seconds:
            bucket.popleft()

        global _sweep_counter
        _sweep_counter += 1
        if _sweep_counter >= _SWEEP_EVERY:
            _sweep_counter = 0
            _prune_expired(now)

        if len(bucket) >= limit:
            retry_after = int(window_seconds - (now - bucket[0])) + 1
            raise HTTPException(
                status_code=429,
                detail="Too many requests. Please try again later.",
                headers={"Retry-After": str(retry_after)},
            )

        bucket.append(now)


def _prune_expired(now: float) -> None:
    """Drop every bucket whose timestamps have all aged out. Called every
    _SWEEP_EVERY checks; O(number of tracked keys) but rare."""
    stale = []
    with _lock:
        for k, bucket in list(_buckets.items()):
            window = _windows.get(k, 60)
            while bucket and now - bucket[0] > window:
                bucket.popleft()
            if not bucket:
                stale.append(k)
        for k in stale:
            del _buckets[k]
            _windows.pop(k, None)


def rate_limit(limit: int, window_seconds: int, scope: str):
    """FastAPI dependency factory: rate_limit(5, 60, "login")."""
    def dependency(request: Request) -> None:
        check_rate_limit(
            request, limit=limit, window_seconds=window_seconds, scope=scope
        )

    return dependency
