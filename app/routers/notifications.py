"""
WebSocket endpoint for real-time job progress notifications.
Connect: ws://host/api/v1/notifications/ws/{user_id}
Server sends JSON messages as the job progresses.

Authentication: send the access token in the Authorization header
("Bearer <token>") or in the "token" query parameter. The token subject
must match the user_id path parameter.

Domain router — mounted only when ENABLE_DOMAIN_ROUTERS=true.
"""

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect, status
from bson import ObjectId
from bson.errors import InvalidId
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.dependencies import get_db, _token_version_matches
from app.utils.security import decode_access_token
import asyncio
import logging

router = APIRouter(
    prefix="/notifications",
    tags=["Notifications"],
)
logger = logging.getLogger(__name__)

# In-memory connection registry {user_id: [WebSocket]}
_connections: dict[str, list[WebSocket]] = {}


def _extract_token(websocket: WebSocket) -> str | None:
    header = websocket.headers.get("authorization", "")
    if header.lower().startswith("bearer "):
        token = header[7:].strip()
        if token:
            return token
    token = websocket.query_params.get("token")
    if token:
        return token.strip()
    return None


async def _authenticate_websocket(
    websocket: WebSocket, user_id: str, database
) -> dict | None:
    token = _extract_token(websocket)
    if not token or not ObjectId.is_valid(user_id):
        return None

    payload = decode_access_token(token)
    if not payload or payload.get("sub") != user_id:
        return None
    if database is None:
        return None

    try:
        user = await database.users.find_one(
            {"_id": ObjectId(user_id), "is_active": True}
        )
    except (InvalidId, TypeError):
        return None
    if not user or not _token_version_matches(payload, user):
        return None
    return user


@router.websocket("/ws/{user_id}")
async def websocket_notifications(
    websocket: WebSocket,
    user_id: str,
    database: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Real-time upload progress and alert stream.
    Client connects once per session; server pushes job updates.
    """
    user = await _authenticate_websocket(websocket, user_id, database)
    if not user:
        # Close before accept so unauthenticated clients never enter.
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await websocket.accept()
    _connections.setdefault(user_id, []).append(websocket)
    logger.info("WS connected: user=%s", user_id)

    try:
        while True:
            # Heartbeat every 30s to keep alive
            await asyncio.sleep(30)
            await websocket.send_json({"type": "ping"})
    except WebSocketDisconnect:
        pass
    finally:
        sockets = _connections.get(user_id)
        if sockets and websocket in sockets:
            sockets.remove(websocket)
        if sockets is not None and not sockets:
            _connections.pop(user_id, None)
        logger.info("WS disconnected: user=%s", user_id)


async def push_to_user(user_id: str, message: dict) -> None:
    """Broadcast a message to all WS connections for a user."""
    sockets = _connections.get(user_id, [])
    dead = []
    for ws in sockets:
        try:
            await ws.send_json(message)
        except Exception:
            dead.append(ws)
    for ws in dead:
        sockets.remove(ws)
