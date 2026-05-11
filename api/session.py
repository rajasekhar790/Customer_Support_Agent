"""Session/state store used by the API to maintain per-conversation state across turns.

Kept minimal: in-memory dict for simplicity. A real deployment would use Redis or the
LangGraph SqliteSaver. The DB-backed ConversationLog still records every message for
the review console + audit.
"""
from __future__ import annotations

from threading import Lock
from typing import Any, Optional

from sqlmodel import select

from db import get_session
from api.models import ConversationLog

_STATE: dict[str, dict[str, Any]] = {}
_LOCK = Lock()


def get(conversation_id: str) -> Optional[dict[str, Any]]:
    with _LOCK:
        return _STATE.get(conversation_id)


def save(conversation_id: str, state: dict[str, Any]) -> None:
    with _LOCK:
        _STATE[conversation_id] = state


def append_message(conversation_id: str, role: str, content: str, channel: str = "chat") -> None:
    with get_session() as s:
        s.add(ConversationLog(conversation_id=conversation_id, role=role, content=content, channel=channel))
        s.commit()


def transcript(conversation_id: str) -> list[ConversationLog]:
    with get_session() as s:
        return list(s.exec(
            select(ConversationLog)
            .where(ConversationLog.conversation_id == conversation_id)
            .order_by(ConversationLog.created_at)
        ))
