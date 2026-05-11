"""Persistence models for API-level concerns: approvals, email outbox, conversation log."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlmodel import Field, SQLModel


class Approval(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    conversation_id: str = Field(index=True)
    tool_name: str
    args_json: str
    rationale: str
    status: str = Field(default="pending", index=True)  # pending | approved | rejected
    reviewer_id: Optional[str] = None
    reviewer_note: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    decided_at: Optional[datetime] = None


class EmailOutbox(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    to_addr: str
    subject: str
    body: str
    conversation_id: str = Field(index=True)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class ConversationLog(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    conversation_id: str = Field(index=True)
    role: str  # user | assistant | system
    content: str
    channel: str  # chat | email
    created_at: datetime = Field(default_factory=datetime.utcnow)
