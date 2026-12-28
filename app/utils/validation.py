from bson import ObjectId
from fastapi import HTTPException


def validate_object_id(value: str, label: str = "id") -> str:
    """Reject malformed MongoDB ids with 422 instead of raising a 500."""
    if not isinstance(value, str) or not ObjectId.is_valid(value):
        raise HTTPException(status_code=422, detail=f"Invalid {label}")
    return value
