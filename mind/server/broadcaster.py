"""Shared websocket broadcaster for live server events."""
from __future__ import annotations

import asyncio
import threading
from typing import Any

from fastapi import WebSocket


_LOCK = threading.Lock()
_CLIENTS: dict[WebSocket, asyncio.AbstractEventLoop] = {}


async def connect(ws: WebSocket) -> None:
    await ws.accept()
    loop = asyncio.get_running_loop()
    with _LOCK:
        _CLIENTS[ws] = loop


def disconnect(ws: WebSocket) -> None:
    with _LOCK:
        _CLIENTS.pop(ws, None)


def publish(event: str, payload: dict[str, Any] | None = None) -> None:
    with _LOCK:
        clients = list(_CLIENTS.items())
    if not clients:
        return
    message = {"event": event, "payload": payload or {}}
    for ws, loop in clients:
        loop.call_soon_threadsafe(lambda w=ws: asyncio.create_task(_send(w, message)))


async def _send(ws: WebSocket, message: dict[str, Any]) -> None:
    try:
        await ws.send_json(message)
    except Exception:
        disconnect(ws)
