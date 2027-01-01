from pydantic import BaseModel, EmailStr, Field, field_validator
from typing import Literal, Optional
from datetime import datetime
import re


class UserRegister(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=72)
    full_name: str = Field(..., min_length=2, max_length=100)
    phone: Optional[str] = None
    # NOTE: no `role` field — role is assigned server-side only. Any
    # client-supplied role is ignored by Pydantic (extra="ignore" default is
    # overridden below to be explicit).

    model_config = {"extra": "ignore"}

    @field_validator("password")
    @classmethod
    def strong_password(cls, v: str) -> str:
        # bcrypt silently truncates at 72 bytes; reject longer input so two
        # different passwords cannot collide after truncation.
        return validate_strong_password(v)

    @field_validator("phone")
    @classmethod
    def valid_phone(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        v = v.strip()
        if not v:
            return None
        if not re.match(r"^\+?[1-9]\d{7,14}$", v):
            raise ValueError("Invalid phone number format. Use format: +1234567890")
        return v


class UserLogin(BaseModel):
    email: EmailStr
    # Bounded so an oversized password cannot reach bcrypt hashing.
    password: str = Field(..., min_length=1, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: Optional[str] = None  # Made optional
    token_type: str = "bearer"
    expires_in: Optional[int] = 3600  # Default 1 hour in seconds


class RefreshTokenRequest(BaseModel):
    # A signed refresh token is a few hundred characters; cap the input so an
    # unbounded string never reaches token decoding.
    refresh_token: str = Field(..., min_length=1, max_length=4096)


class UserOut(BaseModel):
    id: str
    email: str
    full_name: str
    phone: Optional[str] = None
    role: str
    is_active: bool = True  # Added default
    profile_pic: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class UserUpdate(BaseModel):
    full_name: Optional[str] = Field(None, min_length=2, max_length=100)
    phone: Optional[str] = Field(None, max_length=20)
    fcm_token: Optional[str] = Field(None, max_length=4096)

    @field_validator("phone")
    @classmethod
    def valid_phone(cls, v: Optional[str]) -> Optional[str]:
        # Same rule as registration: PATCH /me must not accept a phone value
        # that registration would reject. Empty input means "no phone" so it
        # can never collide on the unique sparse phone index.
        if v is None:
            return None
        v = v.strip()
        if not v:
            return None
        if not re.match(r"^\+?[1-9]\d{7,14}$", v):
            raise ValueError("Invalid phone number format. Use format: +1234567890")
        return v


def validate_strong_password(v: str) -> str:
    """Shared password rule — identical to UserRegister/ChangePassword."""
    if len(v.encode("utf-8")) > 72:
        raise ValueError("Password must be at most 72 bytes")
    if not re.search(r"[A-Z]", v):
        raise ValueError("Password must contain an uppercase letter")
    if not re.search(r"[a-z]", v):
        raise ValueError("Password must contain a lowercase letter")
    if not re.search(r"[0-9]", v):
        raise ValueError("Password must contain a digit")
    if not re.search(r"[!@#$%^&*(),.?\":{}|<>]", v):
        raise ValueError("Password must contain a special character")
    return v


class ChangePassword(BaseModel):
    old_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=8, max_length=72)
    
    @field_validator("new_password")
    @classmethod
    def strong_password(cls, v: str) -> str:
        return validate_strong_password(v)


class ForgotPasswordRequest(BaseModel):
    email: EmailStr


class ResetPasswordRequest(BaseModel):
    # Token is urlsafe-base64 (~43 chars for 32 bytes); cap input anyway.
    token: str = Field(..., min_length=10, max_length=256)
    new_password: str = Field(..., min_length=8, max_length=72)

    @field_validator("new_password")
    @classmethod
    def strong_password(cls, v: str) -> str:
        return validate_strong_password(v)