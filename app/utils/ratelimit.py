"""Rate limiting behind a small swappable interface.

The default backend is ``InMemoryRateLimiter`` — a per-process sliding-window
counter. The public helpers (``check_rate_limit``, ``check_user_rate_limit``,
``rate_limit``) go through ``get_rate_limiter()`` so a distributed backend
(e.g. Redis) can be swapped in later by implementing ``RateLimiter.hit`` and
calling ``set_rate_limiter`` at startup — no call-site changes needed.

SINGLE-WORKER ASSUMPTION: the in-memory backend keeps counters in this
process only. It is correct for the current deployment (one uvicorn worker /
Modal container at a time) but MUST NOT be used with multiple workers or
replicas — each would enforce only 1/N of the intended limit. Before scaling
out, swap in a shared backend.

Client IP handling: X-Forwarded-For is ignored unless TRUSTED_PROXY_HOPS is
set to the exact number of trusted proxy hops in front of the app. Then the
entry added by the last trusted proxy is used, so a client-supplied header
cannot spoof the address arbitrarily.
"""
import ipaddress
import threading
import time
from collections import defaultdict, deque
from typing import Protocol

from fastapi import HTTPException, Request

from app.config import settings


class RateLimiter(Protocol):
    """Sliding-window rate limiter contract.

    ``hit`` records one attempt for ``key`` and returns ``None`` when allowed,
    or the suggested Retry-After seconds when the limit is exceeded.
    Implementations must be safe for concurrent use.
    """

    def hit(self, key: str, *, limit: int, window_seconds: int) -> int | None:
        ...


class InMemoryRateLimiter:
    """Per-process sliding-window counter (default backend).

    State lives in this instance only — see the module docstring for the
    single-worker assumption.
    """

    def __init__(self) -> None:
        # key -> deque of monotonic timestamps inside the current window
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        # key -> the window_seconds it was last checked with (windows can
        # differ per endpoint, so pruning needs each key's own window).
        self._windows: dict[str, int] = {}
        self._lock = threading.RLock()
        # FastAPI runs sync dependencies in a threadpool, so several requests
        # can enter at the same time. The lock protects buckets during reads,
        # appends and the periodic prune (RLock because the sweep runs from
        # inside the locked section).
        self._sweep_counter = 0
        self._sweep_every = 256

    def hit(self, key: str, *, limit: int, window_seconds: int) -> int | None:
        now = time.monotonic()
        with self._lock:
            self._windows[key] = window_seconds
            bucket = self._buckets[key]

            while bucket and now - bucket[0] > window_seconds:
                bucket.popleft()

            self._sweep_counter += 1
            if self._sweep_counter >= self._sweep_every:
                self._sweep_counter = 0
                self._prune_expired(now)

            if len(bucket) >= limit:
                return int(window_seconds - (now - bucket[0])) + 1

            bucket.append(now)
            return None

    def _prune_expired(self, now: float) -> None:
        """Drop every bucket whose timestamps have all aged out. Called every
        _sweep_every hits; O(number of tracked keys) but rare."""
        stale = []
        with self._lock:
            for k, bucket in list(self._buckets.items()):
                window = self._windows.get(k, 60)
                while bucket and now - bucket[0] > window:
                    bucket.popleft()
                if not bucket:
                    stale.append(k)
            for k in stale:
                del self._buckets[k]
                self._windows.pop(k, None)

    def reset(self) -> None:
        """Drop all counters (tests)."""
        with self._lock:
            self._buckets.clear()
            self._windows.clear()
            self._sweep_counter = 0


_default_limiter: RateLimiter = InMemoryRateLimiter()

# Backwards-compatible aliases used by tests/conftest.py to clear buckets
# between cases. They point at the default limiter's state.
_buckets = getattr(_default_limiter, "_buckets")
_windows = getattr(_default_limiter, "_windows")
_lock = getattr(_default_limiter, "_lock")


def get_rate_limiter() -> RateLimiter:
    """Return the active rate limiter (in-memory by default)."""
    return _default_limiter


def _prune_expired(now: float) -> None:
    """Backwards-compatible shim for tests that prune the default backend."""
    limiter = _default_limiter
    prune = getattr(limiter, "_prune_expired", None)
    if prune is not None:
        prune(now)


def set_rate_limiter(limiter: RateLimiter) -> None:
    """Swap the active backend (e.g. a future Redis implementation)."""
    global _default_limiter, _buckets, _windows, _lock
    _default_limiter = limiter
    # Re-alias test hooks when the new backend exposes the same internals.
    _buckets = getattr(limiter, "_buckets", _buckets)
    _windows = getattr(limiter, "_windows", _windows)
    _lock = getattr(limiter, "_lock", _lock)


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


def _check(key: str, *, limit: int, window_seconds: int) -> None:
    retry_after = get_rate_limiter().hit(
        key, limit=limit, window_seconds=window_seconds
    )
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )


def check_rate_limit(
    request: Request,
    *,
    limit: int,
    window_seconds: int,
    scope: str,
) -> None:
    """Raise 429 when `scope` has seen more than `limit` hits from this IP
    within `window_seconds`."""
    _check(
        f"{scope}:{_client_ip(request)}",
        limit=limit,
        window_seconds=window_seconds,
    )


def check_user_rate_limit(
    user_id: str,
    *,
    limit: int,
    window_seconds: int,
    scope: str,
) -> None:
    """Raise 429 when this account has seen more than `limit` hits for
    `scope` within `window_seconds`. Same backend as check_rate_limit,
    keyed by account/email instead of client IP."""
    _check(
        f"{scope}:user:{user_id}",
        limit=limit,
        window_seconds=window_seconds,
    )


def rate_limit(limit: int, window_seconds: int, scope: str):
    """FastAPI dependency factory: rate_limit(5, 60, "login")."""
    def dependency(request: Request) -> None:
        check_rate_limit(
            request, limit=limit, window_seconds=window_seconds, scope=scope
        )

    return dependency
