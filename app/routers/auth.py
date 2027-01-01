import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status
from starlette.concurrency import run_in_threadpool
from motor.motor_asyncio import AsyncIOMotorDatabase
from bson import ObjectId
from pymongo.errors import DuplicateKeyError

from app.config import settings
from app.dependencies import get_db, get_current_active_user
from app.utils.security import (
    hash_password,
    verify_password,
    create_access_token,
    create_refresh_token,
    decode_refresh_token,
)
from app.schemas.user import (
    UserRegister,
    UserLogin,
    TokenResponse,
    RefreshTokenRequest,
    UserOut,
    UserUpdate,
    ChangePassword,
    ForgotPasswordRequest,
    ResetPasswordRequest,
)
from app.schemas.common import DataResponse
from app.utils.ratelimit import rate_limit, check_user_rate_limit
from app.utils.audit import log_audit
from app.services import email_service

router = APIRouter(
    prefix="/auth",
    tags=["Auth"],
)

# Lazily-computed bcrypt hash used only to equalize login timing for unknown
# emails (a real hash keeps verify_password on the same code path).
_dummy_password_hash: str | None = None


def _get_dummy_password_hash() -> str:
    global _dummy_password_hash
    if _dummy_password_hash is None:
        _dummy_password_hash = hash_password("not-a-real-password")
    return _dummy_password_hash


def require_database(database):
    """503 when MongoDB is unreachable.

    Called inside handlers (after body validation) rather than as a
    dependency, so malformed input still returns 422 while the database is
    down instead of being masked by a 503.
    """
    if database is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable",
        )
    return database


# ---------- Refresh-token storage helpers ----------
# Refresh tokens are opaque to the client and stored only as SHA-256 hashes.
# Each token has a unique `jti` plus a `family_id` shared by every token in one
# login chain, so rotation can be tracked and token replay can revoke the whole
# chain. Access and refresh tokens also carry `tv` (the user's token_version);
# changing the password bumps the version and invalidates every old token.

def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(value):
    """PyMongo returns naive UTC datetimes; normalize before comparing."""
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _token_version(user: dict) -> int:
    """Existing users created before token versioning have no field -> 0."""
    try:
        return int(user.get("token_version", 0) or 0)
    except (TypeError, ValueError):
        return 0


async def _store_refresh_token(
    db,
    token: str,
    *,
    user_id: str,
    token_version: int,
    family_id: str | None = None,
    now: datetime | None = None,
) -> str:
    payload = decode_refresh_token(token)
    jti = payload.get("jti") if payload else None
    if not isinstance(jti, str) or not jti:
        raise RuntimeError("Issued refresh token has no jti")
    issued = now or _utcnow()
    await db.refresh_tokens.insert_one({
        "_id": jti,
        "user_id": user_id,
        "token_hash": _hash_token(token),
        "family_id": family_id or jti,
        "token_version": token_version,
        "created_at": issued,
        "expires_at": issued + timedelta(days=settings.JWT_REFRESH_TOKEN_EXPIRE_DAYS),
        "revoked_at": None,
        "replaced_by": None,
    })
    return token


async def _revoke_refresh_family(db, family_id: str, now: datetime | None = None) -> None:
    await db.refresh_tokens.update_many(
        {"family_id": family_id, "revoked_at": None},
        {"$set": {"revoked_at": now or _utcnow()}},
    )


async def _revoke_all_user_tokens(db, user_id: str, now: datetime | None = None) -> None:
    await db.refresh_tokens.update_many(
        {"user_id": user_id, "revoked_at": None},
        {"$set": {"revoked_at": now or _utcnow()}},
    )


@router.post(
    "/register",
    response_model=DataResponse[UserOut],
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit(
        settings.REGISTER_RATE_LIMIT,
        settings.RATE_LIMIT_WINDOW_SECONDS,
        "auth.register",
    ))],
)
async def register(
    data: UserRegister,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    db = require_database(db)
    existing = await db.users.find_one({"email": data.email})

    if existing:
        log_audit("register", outcome="failure", reason="email_exists", email=data.email)
        raise HTTPException(409, "Email already registered")

    # Role is never taken from the request body: public registration always
    # creates a non-privileged "farmer" account. Privileged roles are granted
    # out-of-band (e.g. direct DB update by an administrator).
    user = {
        "email": data.email,
        # bcrypt is CPU-bound (rounds=12, ~250 ms). Run it off the event loop
        # so other requests (health checks, scans) are not stalled.
        "hashed_password": await run_in_threadpool(hash_password, data.password),
        "full_name": data.full_name,
        "role": "farmer",
        "is_active": True,
        "token_version": 0,
        "created_at": datetime.now(timezone.utc),
        "updated_at": datetime.now(timezone.utc),
    }
    # Store phone only when provided — the unique sparse index on `phone`
    # would otherwise treat every phone=null document as a duplicate.
    if data.phone is not None:
        user["phone"] = data.phone

    try:
        result = await db.users.insert_one(user)
    except DuplicateKeyError:
        # Unique index on email fired (race with a concurrent register).
        log_audit("register", outcome="failure", reason="email_exists", email=data.email)
        raise HTTPException(409, "Email already registered")
    user["_id"] = result.inserted_id
    log_audit(
        "register", outcome="success", user_id=str(user["_id"]), email=user["email"]
    )

    return DataResponse(
        message="Registration successful",
        data=UserOut(
            id=str(user["_id"]),
            email=user["email"],
            full_name=user["full_name"],
            phone=user.get("phone"),
            role=user["role"],
            is_active=True,
            profile_pic=user.get("profile_pic"),
            created_at=user["created_at"],
        ),
    )


@router.post(
    "/login",
    response_model=TokenResponse,
    dependencies=[Depends(rate_limit(
        settings.LOGIN_RATE_LIMIT,
        settings.RATE_LIMIT_WINDOW_SECONDS,
        "auth.login",
    ))],
)
async def login(
    data: UserLogin,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    db = require_database(db)
    user = await db.users.find_one({"email": data.email})

    if not user:
        # Run a bcrypt verify against a dummy hash so unknown-email and
        # wrong-password logins take similar time (no user enumeration via
        # response timing). Both steps run off the event loop.
        dummy_hash = await run_in_threadpool(_get_dummy_password_hash)
        await run_in_threadpool(verify_password, data.password, dummy_hash)
        log_audit("login", outcome="failure", reason="unknown_email", email=data.email)
        raise HTTPException(401, "Invalid credentials")

    if not await run_in_threadpool(verify_password, data.password, user["hashed_password"]):
        log_audit("login", outcome="failure", reason="invalid_password", email=data.email)
        raise HTTPException(401, "Invalid credentials")

    if not user.get("is_active", True):
        log_audit(
            "login",
            outcome="failure",
            reason="inactive_account",
            user_id=str(user["_id"]),
            email=data.email,
        )
        raise HTTPException(401, "Account is inactive")

    user_id = str(user["_id"])
    tv = _token_version(user)

    access_token = create_access_token(
        subject=user_id,
        extra={
            "email": user["email"],
            "role": user["role"],
        },
        token_version=tv,
    )

    refresh_token = create_refresh_token(subject=user_id, token_version=tv)
    await _store_refresh_token(db, refresh_token, user_id=user_id, token_version=tv)
    log_audit("login", outcome="success", user_id=user_id, email=user["email"])

    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        expires_in=settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )


@router.get(
    "/me",
    response_model=DataResponse[UserOut],
)
async def get_me(
    current_user=Depends(get_current_active_user),
):
    return DataResponse(
        data=UserOut(
            id=str(current_user["_id"]),
            email=current_user["email"],
            full_name=current_user["full_name"],
            phone=current_user.get("phone"),
            role=current_user["role"],
            is_active=current_user.get("is_active", True),
            profile_pic=current_user.get("profile_pic"),
            created_at=current_user["created_at"],
        )
    )


@router.post(
    "/refresh-token",
    response_model=TokenResponse,
    dependencies=[Depends(rate_limit(
        settings.REFRESH_RATE_LIMIT,
        settings.RATE_LIMIT_WINDOW_SECONDS,
        "auth.refresh",
    ))],
)
async def refresh(
    body: RefreshTokenRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    db = require_database(db)
    payload = decode_refresh_token(body.refresh_token)

    if payload is None:
        raise HTTPException(401, "Invalid refresh token")

    jti = payload.get("jti")
    user_id = payload.get("sub")
    if (
        not isinstance(jti, str)
        or not jti
        or not isinstance(user_id, str)
        or not ObjectId.is_valid(user_id)
    ):
        raise HTTPException(401, "Invalid refresh token")

    now = _utcnow()
    token_doc = await db.refresh_tokens.find_one({"_id": jti})
    if not token_doc:
        # Unknown token (never issued here, or issued before rotation was
        # enabled): reject. Users simply sign in again.
        raise HTTPException(401, "Invalid refresh token")

    family_id = token_doc.get("family_id") or jti
    stored_hash = token_doc.get("token_hash")
    if not isinstance(stored_hash, str) or not hmac.compare_digest(
        stored_hash, _hash_token(body.refresh_token)
    ):
        raise HTTPException(401, "Invalid refresh token")

    # Replay protection: a token that was already rotated or revoked must not
    # work again. Revoke the whole chain so a stolen token cannot keep a
    # session alive after the legitimate client rotates it.
    if token_doc.get("revoked_at") is not None:
        log_audit(
            "refresh_replay",
            outcome="blocked",
            user_id=user_id,
            reason="revoked_token_reused",
        )
        await _revoke_refresh_family(db, family_id, now)
        raise HTTPException(401, "Invalid refresh token")

    expires_at = _as_utc(token_doc.get("expires_at"))
    if expires_at is None or expires_at <= now:
        raise HTTPException(401, "Invalid refresh token")

    token_tv = _token_version(token_doc)
    if token_doc.get("user_id") != user_id or payload.get("tv", 0) != token_tv:
        await _revoke_refresh_family(db, family_id, now)
        raise HTTPException(401, "Invalid refresh token")

    user = await db.users.find_one({"_id": ObjectId(user_id)})
    if not user or not user.get("is_active", True):
        await _revoke_refresh_family(db, family_id, now)
        raise HTTPException(401, "Invalid refresh token")

    current_tv = _token_version(user)
    if current_tv != token_tv:
        # Password change (or admin bump) invalidated every old session.
        await _revoke_all_user_tokens(db, user_id, now)
        raise HTTPException(401, "Invalid refresh token")

    new_refresh = create_refresh_token(subject=user_id, token_version=current_tv)
    new_payload = decode_refresh_token(new_refresh)
    new_jti = new_payload.get("jti") if new_payload else None
    if not isinstance(new_jti, str) or not new_jti:
        raise HTTPException(401, "Invalid refresh token")

    # Store the successor BEFORE consuming the presented token. If a
    # concurrent request wins the consume race, its replay handler revokes
    # the whole family — including this new token, which is already stored
    # with the same family_id and revoked_at=None.
    await _store_refresh_token(
        db,
        new_refresh,
        user_id=user_id,
        token_version=current_tv,
        family_id=family_id,
        now=now,
    )

    # Atomic consume of the presented token. If two requests race with the
    # same token, only one update matches revoked_at=None; the loser is
    # treated as a replay and kills the family (new token included).
    updated = await db.refresh_tokens.find_one_and_update(
        {"_id": jti, "revoked_at": None, "token_hash": stored_hash},
        {"$set": {"revoked_at": now, "replaced_by": new_jti}},
    )
    if updated is None:
        log_audit(
            "refresh_replay",
            outcome="blocked",
            user_id=user_id,
            reason="concurrent_reuse",
        )
        await _revoke_refresh_family(db, family_id, now)
        raise HTTPException(401, "Invalid refresh token")

    access_token = create_access_token(
        subject=user_id,
        extra={
            "email": user["email"],
            "role": user["role"],
        },
        token_version=current_tv,
    )

    return TokenResponse(
        access_token=access_token,
        refresh_token=new_refresh,
        token_type="bearer",
        expires_in=settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )


@router.post(
    "/logout",
    response_model=dict,
    dependencies=[Depends(rate_limit(
        settings.LOGOUT_RATE_LIMIT,
        settings.RATE_LIMIT_WINDOW_SECONDS,
        "auth.logout",
    ))],
)
async def logout(
    body: RefreshTokenRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Revoke the refresh-token chain for this session.

    Idempotent and deliberately generic: an unknown, expired or already
    revoked token still returns success so the endpoint cannot be used to
    probe token state. Access tokens stay stateless and expire on their own.
    """
    db = require_database(db)
    payload = decode_refresh_token(body.refresh_token)
    logged_user_id = None
    if payload is not None:
        jti = payload.get("jti")
        if isinstance(jti, str) and jti:
            token_doc = await db.refresh_tokens.find_one({"_id": jti})
            stored_hash = token_doc.get("token_hash") if token_doc else None
            if (
                token_doc
                and isinstance(stored_hash, str)
                and hmac.compare_digest(stored_hash, _hash_token(body.refresh_token))
            ):
                await _revoke_refresh_family(db, token_doc.get("family_id") or jti)
                logged_user_id = token_doc.get("user_id") or payload.get("sub")

    log_audit(
        "logout",
        outcome="success",
        user_id=logged_user_id,
        revoked=logged_user_id is not None,
    )
    return {
        "success": True,
        "message": "Logged out",
    }


@router.patch(
    "/me",
    response_model=DataResponse[UserOut],
)
async def update_me(
    body: UserUpdate,
    current_user=Depends(get_current_active_user),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    db = require_database(db)
    update = {
        k: v
        for k, v in body.model_dump().items()
        if v is not None
    }

    update["updated_at"] = datetime.now(timezone.utc)

    try:
        await db.users.update_one(
            {"_id": current_user["_id"]},
            {"$set": update},
        )
    except DuplicateKeyError:
        # Unique sparse index on `phone` fired — another account owns it.
        raise HTTPException(409, "Phone number already in use")

    user = await db.users.find_one({"_id": current_user["_id"]})

    return DataResponse(
        data=UserOut(
            id=str(user["_id"]),
            email=user["email"],
            full_name=user["full_name"],
            phone=user.get("phone"),
            role=user["role"],
            is_active=user.get("is_active", True),
            profile_pic=user.get("profile_pic"),
            created_at=user["created_at"],
        )
    )


@router.post(
    "/change-password",
    response_model=dict,
    dependencies=[Depends(rate_limit(
        settings.CHANGE_PASSWORD_RATE_LIMIT,
        settings.RATE_LIMIT_WINDOW_SECONDS,
        "auth.change_password",
    ))],
)
async def change_password(
    body: ChangePassword,
    current_user=Depends(get_current_active_user),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    db = require_database(db)
    if not await run_in_threadpool(
        verify_password, body.old_password, current_user["hashed_password"]
    ):
        log_audit(
            "password_change",
            outcome="failure",
            reason="invalid_old_password",
            user_id=str(current_user["_id"]),
        )
        raise HTTPException(400, "Old password is incorrect")

    now = datetime.now(timezone.utc)
    new_hash = await run_in_threadpool(hash_password, body.new_password)
    # Bump token_version atomically (missing field becomes 1 for existing
    # users) and revoke every refresh chain for this account. Old access
    # tokens then fail the version check in dependencies.py.
    await db.users.update_one(
        {"_id": current_user["_id"]},
        {
            "$set": {
                "hashed_password": new_hash,
                "updated_at": now,
            },
            "$inc": {"token_version": 1},
        },
    )
    await _revoke_all_user_tokens(db, str(current_user["_id"]), now)
    log_audit(
        "password_change",
        outcome="success",
        user_id=str(current_user["_id"]),
    )

    return {
        "success": True,
        "message": "Password changed successfully",
    }


# ---------- Password reset (forgot / reset) ----------
#
# The emailed token is 32 bytes of urlsafe randomness. Only its SHA-256 hash
# is stored, so a database leak cannot be used to reset passwords. Tokens are
# single-use, expire after RESET_TOKEN_TTL_MINUTES, and a fresh request
# invalidates every earlier unused token for that account.

_FORGOT_MESSAGE = "If this email is registered, a reset link has been sent"
_RESET_INVALID_MESSAGE = "This reset link is invalid or has expired. Please request a new one."


def _reset_link(token: str) -> str:
    base = settings.FRONTEND_BASE_URL.rstrip("/")
    return f"{base}/reset-password?token={token}"


@router.post(
    "/forgot-password",
    response_model=dict,
    dependencies=[Depends(rate_limit(
        settings.FORGOT_PASSWORD_RATE_LIMIT,
        settings.PASSWORD_RESET_WINDOW_SECONDS,
        "auth.forgot_password",
    ))],
)
async def forgot_password(
    body: ForgotPasswordRequest,
    background_tasks: BackgroundTasks,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    db = require_database(db)

    # Per-email limit runs for every request — registered or not — so the
    # throttle itself does not reveal which addresses exist.
    check_user_rate_limit(
        f"email:{body.email.lower()}",
        limit=settings.FORGOT_PASSWORD_EMAIL_LIMIT,
        window_seconds=settings.PASSWORD_RESET_WINDOW_SECONDS,
        scope="auth.forgot_password.email",
    )

    user = await db.users.find_one({"email": body.email})

    if not user:
        # Equalize timing with the registered path: a real bcrypt hash plus
        # the DB round-trips a token insert would have cost. No token is
        # generated and no email is queued — the response stays identical.
        await run_in_threadpool(_get_dummy_password_hash)
        await run_in_threadpool(hash_password, "dummy-reset-timing")
        log_audit("forgot_password", outcome="failure", reason="unknown_email", email=body.email)
        return {"success": True, "message": _FORGOT_MESSAGE}

    user_id = str(user["_id"])
    now = _utcnow()
    ttl = timedelta(minutes=settings.RESET_TOKEN_TTL_MINUTES)

    # One live token per account: mark every older unused token used before
    # issuing the new one.
    await db.password_resets.update_many(
        {"user_id": user_id, "used": False},
        {"$set": {"used": True, "used_at": now}},
    )

    token = secrets.token_urlsafe(32)
    await db.password_resets.insert_one({
        "user_id": user_id,
        "token_hash": _hash_token(token),
        "expires_at": now + ttl,
        "used": False,
        "created_at": now,
    })

    reset_url = _reset_link(token)
    to_email = user["email"]
    background_tasks.add_task(email_service.send_password_reset_email, to_email, reset_url)

    log_audit("forgot_password", outcome="success", user_id=user_id)
    return {"success": True, "message": _FORGOT_MESSAGE}


@router.post(
    "/reset-password",
    response_model=dict,
    dependencies=[Depends(rate_limit(
        settings.RESET_PASSWORD_RATE_LIMIT,
        settings.PASSWORD_RESET_WINDOW_SECONDS,
        "auth.reset_password",
    ))],
)
async def reset_password(
    body: ResetPasswordRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    db = require_database(db)

    token_hash = _hash_token(body.token)
    record = await db.password_resets.find_one({"token_hash": token_hash})

    now = _utcnow()
    invalid = (
        record is None
        or record.get("used") is True
        or _as_utc(record.get("expires_at")) is None
        or _as_utc(record.get("expires_at")) <= now
        or not isinstance(record.get("token_hash"), str)
        or not hmac.compare_digest(record["token_hash"], token_hash)
    )
    if invalid:
        log_audit("reset_password", outcome="failure", reason="invalid_token")
        raise HTTPException(400, _RESET_INVALID_MESSAGE)

    user_id = record.get("user_id")
    if not isinstance(user_id, str) or not ObjectId.is_valid(user_id):
        raise HTTPException(400, _RESET_INVALID_MESSAGE)

    user = await db.users.find_one({"_id": ObjectId(user_id)})
    if not user:
        raise HTTPException(400, _RESET_INVALID_MESSAGE)

    # Same update as change-password: new bcrypt hash, token_version bump
    # (invalidates every access token) and revocation of all refresh chains.
    new_hash = await run_in_threadpool(hash_password, body.new_password)
    await db.users.update_one(
        {"_id": user["_id"]},
        {
            "$set": {
                "hashed_password": new_hash,
                "updated_at": now,
            },
            "$inc": {"token_version": 1},
        },
    )
    await _revoke_all_user_tokens(db, user_id, now)
    await db.password_resets.update_one(
        {"_id": record["_id"]},
        {"$set": {"used": True, "used_at": now}},
    )

    log_audit("reset_password", outcome="success", user_id=user_id)
    return {"success": True, "message": "Password reset successfully. You can now sign in."}
