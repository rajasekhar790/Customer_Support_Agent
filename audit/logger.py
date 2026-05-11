"""Append-only audit log for every tool invocation and HITL decision."""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Optional

from sqlmodel import Field, SQLModel, select

from db import get_session


class AuditEntry(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    ts: datetime = Field(default_factory=datetime.utcnow, index=True)
    conversation_id: str = Field(index=True)
    actor: str  # "agent" | "human:<reviewer_id>" | "system"
    action: str  # tool name or event name
    args_json: str = ""
    result_json: str = ""
    approval_id: Optional[int] = Field(default=None, index=True)
    success: bool = True


_SENSITIVE_KEYS = {"password", "otp", "code", "token", "card", "ssn"}


def _redact(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: ("***" if k.lower() in _SENSITIVE_KEYS else _redact(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_redact(v) for v in obj]
    return obj


def record(
    *,
    conversation_id: str,
    actor: str,
    action: str,
    args: dict[str, Any] | None = None,
    result: Any = None,
    approval_id: int | None = None,
    success: bool = True,
) -> None:
    entry = AuditEntry(
        conversation_id=conversation_id,
        actor=actor,
        action=action,
        args_json=json.dumps(_redact(args or {}), default=str),
        result_json=json.dumps(_redact(result) if result is not None else {}, default=str),
        approval_id=approval_id,
        success=success,
    )
    with get_session() as s:
        s.add(entry)
        s.commit()


def list_for_conversation(conversation_id: str) -> list[AuditEntry]:
    with get_session() as s:
        return list(s.exec(select(AuditEntry).where(AuditEntry.conversation_id == conversation_id).order_by(AuditEntry.ts)))
