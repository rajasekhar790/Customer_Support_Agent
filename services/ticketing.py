"""Mocked ticketing system."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlmodel import Field, SQLModel, select

from db import get_session
from settings import settings


class Ticket(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    customer_id: str = Field(index=True)
    subject: str
    body: str
    status: str = Field(default="open", index=True)  # open | awaiting_human | resolved | closed
    priority: str = "normal"  # low | normal | high | urgent
    assignee: Optional[str] = None
    conversation_id: Optional[str] = Field(default=None, index=True)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class TicketingError(Exception):
    pass


def _check_fail() -> None:
    if settings.fail_ticketing:
        raise TicketingError("Ticketing system temporarily unavailable")


def create_ticket(
    *,
    customer_id: str,
    subject: str,
    body: str,
    priority: str = "normal",
    conversation_id: str | None = None,
    status: str = "open",
) -> Ticket:
    _check_fail()
    t = Ticket(
        customer_id=customer_id,
        subject=subject,
        body=body,
        priority=priority,
        status=status,
        conversation_id=conversation_id,
    )
    with get_session() as s:
        s.add(t)
        s.commit()
        s.refresh(t)
    return t


def update_ticket(ticket_id: int, **fields) -> Optional[Ticket]:
    _check_fail()
    with get_session() as s:
        t = s.get(Ticket, ticket_id)
        if not t:
            return None
        for k, v in fields.items():
            setattr(t, k, v)
        t.updated_at = datetime.utcnow()
        s.add(t)
        s.commit()
        s.refresh(t)
    return t


def list_tickets(customer_id: str | None = None, status: str | None = None) -> list[Ticket]:
    _check_fail()
    with get_session() as s:
        stmt = select(Ticket)
        if customer_id:
            stmt = stmt.where(Ticket.customer_id == customer_id)
        if status:
            stmt = stmt.where(Ticket.status == status)
        return list(s.exec(stmt.order_by(Ticket.created_at.desc())))


def get_ticket(ticket_id: int) -> Optional[Ticket]:
    _check_fail()
    with get_session() as s:
        return s.get(Ticket, ticket_id)
