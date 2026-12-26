import secrets
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
from jwt import PyJWTError
from passlib.context import CryptContext

from app.config import settings

pwd_context = CryptContext(
    schemes=["bcrypt"],
    bcrypt__rounds=12,
    deprecated="auto",
)

# Decode is pinned to HS256 regardless of the configured algorithm name so a
# token can never talk the verifier into accepting e.g. alg=none or RS256.
_DECODE_ALGORITHMS = ["HS256"]


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(password: str, hashed: str) -> bool:
    return pwd_context.verify(password, hashed)


def _create_token(data: dict, expire_delta: timedelta):
    payload = data.copy()
    now = datetime.now(timezone.utc)
    payload["iat"] = now
    payload["exp"] = now + expire_delta

    # Creation is pinned to the same algorithm as decoding so the two can
    # never diverge; startup also rejects any JWT_ALGORITHM other than HS256.
    return jwt.encode(
        payload,
        settings.JWT_SECRET_KEY,
        algorithm=_DECODE_ALGORITHMS[0],
    )


def create_access_token(subject: str, extra: dict | None = None, token_version: int = 0):

    data: dict[str, Any] = {
        "sub": subject,
        "type": "access",
        "tv": int(token_version or 0),
    }

    if extra:
        data.update(extra)

    return _create_token(
        data,
        timedelta(minutes=settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES),
    )


def create_refresh_token(subject: str, token_version: int = 0):
    return _create_token(
        {
            "sub": subject,
            "type": "refresh",
            # Unique token id: stored server-side so each refresh token can be
            # rotated, revoked and checked for replay.
            "jti": secrets.token_urlsafe(24),
            "tv": int(token_version or 0),
        },
        timedelta(days=settings.JWT_REFRESH_TOKEN_EXPIRE_DAYS),
    )


def _decode_token(token: str) -> dict | None:
    try:
        payload = jwt.decode(
            token,
            settings.JWT_SECRET_KEY,
            algorithms=_DECODE_ALGORITHMS,
            options={"require": ["exp", "sub"]},
        )
    except PyJWTError:
        return None

    # A token without a usable subject is never valid.
    if not payload.get("sub"):
        return None

    return payload


def decode_access_token(token: str):
    payload = _decode_token(token)
    if payload is None:
        return None

    # Callers only ever see a payload of the expected token type.
    if payload.get("type") != "access":
        return None

    return payload


def decode_refresh_token(token: str):
    payload = _decode_token(token)
    if payload is None:
        return None

    if payload.get("type") != "refresh":
        return None

    return payload
