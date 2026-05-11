"""Shared SQLModel database engine + session helpers."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlmodel import Session, SQLModel, create_engine

from settings import settings

engine = create_engine(settings.db_url, echo=False, connect_args={"check_same_thread": False})


def init_db() -> None:
    # Import models so SQLModel sees them before create_all
    from audit.logger import AuditEntry  # noqa: F401
    from services.ticketing import Ticket  # noqa: F401
    from services.crm import Customer, VerificationCode  # noqa: F401
    from services.billing import Subscription, RefundRecord  # noqa: F401
    from api.models import Approval, EmailOutbox, ConversationLog  # noqa: F401

    SQLModel.metadata.create_all(engine)


@contextmanager
def get_session() -> Iterator[Session]:
    with Session(engine) as session:
        yield session
