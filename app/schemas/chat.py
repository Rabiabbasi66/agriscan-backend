"""Request and response models for POST /api/v1/chat (Disease Advisor)."""
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.config import settings

# Upper bounds applied before the settings limit: history sent by the browser
# is capped, and older turns beyond CHAT_MAX_HISTORY_TURNS are dropped by the
# service layer.
MAX_HISTORY_ITEMS = 12
MAX_TURN_CHARS = 2000
MAX_PREDICTION_ID_CHARS = 64


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=MAX_TURN_CHARS)

    @field_validator("content")
    @classmethod
    def _strip_content(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("content must not be blank")
        return value


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    prediction_id: str | None = Field(default=None, max_length=MAX_PREDICTION_ID_CHARS)
    history: list[ChatTurn] = Field(default_factory=list, max_length=MAX_HISTORY_ITEMS)
    # Answer language: English or Urdu script. The user may type in either
    # language or Roman Urdu; the reply follows this option.
    language: Literal["en", "ur"] = "en"

    @field_validator("message")
    @classmethod
    def _check_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message must not be blank")
        limit = settings.CHAT_MAX_MESSAGE_CHARS
        if len(value) > limit:
            raise ValueError(f"message must be at most {limit} characters")
        return value

    @field_validator("prediction_id")
    @classmethod
    def _blank_prediction_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class ChatSource(BaseModel):
    title: str
    url: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[ChatSource]
    used_prediction: bool
