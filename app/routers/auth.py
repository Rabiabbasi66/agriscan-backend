from fastapi import APIRouter, Depends, HTTPException, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from datetime import datetime, timezone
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
)
from app.schemas.common import DataResponse
from app.utils.ratelimit import rate_limit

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


@router.post(
    "/register",
    response_model=DataResponse[UserOut],
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit(5, 60, "auth.register"))],
)
async def register(
    data: UserRegister,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    db = require_database(db)
    existing = await db.users.find_one({"email": data.email})

    if existing:
        raise HTTPException(409, "Email already registered")

    # Role is never taken from the request body: public registration always
    # creates a non-privileged "farmer" account. Privileged roles are granted
    # out-of-band (e.g. direct DB update by an administrator).
    user = {
        "email": data.email,
        "hashed_password": hash_password(data.password),
        "full_name": data.full_name,
        "role": "farmer",
        "is_active": True,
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
        raise HTTPException(409, "Email already registered")
    user["_id"] = result.inserted_id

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
    dependencies=[Depends(rate_limit(5, 60, "auth.login"))],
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
        # response timing).
        verify_password(data.password, _get_dummy_password_hash())
        raise HTTPException(401, "Invalid credentials")

    if not verify_password(data.password, user["hashed_password"]):
        raise HTTPException(401, "Invalid credentials")

    if not user.get("is_active", True):
        raise HTTPException(401, "Account is inactive")

    access_token = create_access_token(
        subject=str(user["_id"]),
        extra={
            "email": user["email"],
            "role": user["role"],
        },
    )

    refresh_token = create_refresh_token(
        subject=str(user["_id"])
    )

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


# Refresh tokens are not rotated: the presented refresh token is echoed back
# unchanged. Logout is client-side only — the SPA simply discards both tokens;
# there is no server-side revocation list.
@router.post(
    "/refresh-token",
    response_model=TokenResponse,
)
async def refresh(
    body: RefreshTokenRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    db = require_database(db)
    payload = decode_refresh_token(body.refresh_token)

    if payload is None:
        raise HTTPException(401, "Invalid refresh token")

    user_id = payload["sub"]

    # A malformed sub would make ObjectId() raise — reject as 401, not 500.
    if not ObjectId.is_valid(user_id):
        raise HTTPException(401, "Invalid refresh token")

    user = await db.users.find_one({"_id": ObjectId(user_id)})

    if not user or not user.get("is_active", True):
        raise HTTPException(401, "User not found")

    access_token = create_access_token(
        subject=user_id,
        extra={
            "email": user["email"],
            "role": user["role"],
        },
    )

    return TokenResponse(
        access_token=access_token,
        refresh_token=body.refresh_token,
        token_type="bearer",
        expires_in=settings.JWT_ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )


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
)
async def change_password(
    body: ChangePassword,
    current_user=Depends(get_current_active_user),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    db = require_database(db)
    if not verify_password(body.old_password, current_user["hashed_password"]):
        raise HTTPException(400, "Old password is incorrect")

    await db.users.update_one(
        {"_id": current_user["_id"]},
        {"$set": {
            "hashed_password": hash_password(body.new_password),
            "updated_at": datetime.now(timezone.utc),
        }},
    )

    return {
        "success": True,
        "message": "Password changed successfully",
    }