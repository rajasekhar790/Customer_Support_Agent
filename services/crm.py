"""Mocked CRM / customer profile service with simulated OTP verification."""
from __future__ import annotations

import random
import string
from datetime import datetime, timedelta
from typing import Optional

import structlog
from sqlmodel import Field, SQLModel, select

from db import get_session
from settings import settings

log = structlog.get_logger(__name__)


class Customer(SQLModel, table=True):
    id: str = Field(primary_key=True)
    email: str = Field(index=True)
    name: str
    plan: str = "starter"  # starter | pro | enterprise
    created_at: datetime = Field(default_factory=datetime.utcnow)
    last_summary: str = ""  # rolling conversation summary for memory


class VerificationCode(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    customer_id: str = Field(index=True)
    code: str
    expires_at: datetime
    used: bool = False


class CRMError(Exception):
    pass


def _check_fail() -> None:
    if settings.fail_crm:
        raise CRMError("CRM temporarily unavailable")


def seed_demo_data() -> None:
    """Idempotent seed for demo customers."""
    demo = [
        Customer(id="cust_001", email="alice@example.com", name="Alice Adams", plan="pro"),
        Customer(id="cust_002", email="bob@example.com", name="Bob Brown", plan="starter"),
        Customer(id="cust_003", email="carol@example.com", name="Carol Chen", plan="enterprise"),
    ]
    with get_session() as s:
        for c in demo:
            if not s.get(Customer, c.id):
                s.add(c)
        s.commit()


def get_customer(customer_id: str) -> Optional[Customer]:
    _check_fail()
    with get_session() as s:
        return s.get(Customer, customer_id)


def find_by_email(email: str) -> Optional[Customer]:
    _check_fail()
    with get_session() as s:
        return s.exec(select(Customer).where(Customer.email == email)).first()


def issue_verification_code(customer_id: str) -> str:
    """Generate an OTP. In a real system this would email/SMS; here we log it."""
    _check_fail()
    code = "".join(random.choices(string.digits, k=6))
    rec = VerificationCode(
        customer_id=customer_id,
        code=code,
        expires_at=datetime.utcnow() + timedelta(minutes=10),
    )
    with get_session() as s:
        s.add(rec)
        s.commit()
    log.info("otp.issued", customer_id=customer_id, code=code)  # demo only
    return code


def verify_code(customer_id: str, code: str) -> bool:
    _check_fail()
    with get_session() as s:
        rec = s.exec(
            select(VerificationCode)
            .where(VerificationCode.customer_id == customer_id)
            .where(VerificationCode.code == code)
            .where(VerificationCode.used == False)  # noqa: E712
        ).first()
        if not rec or rec.expires_at < datetime.utcnow():
            return False
        rec.used = True
        s.add(rec)
        s.commit()
        return True


def update_summary(customer_id: str, summary: str) -> None:
    _check_fail()
    with get_session() as s:
        c = s.get(Customer, customer_id)
        if c:
            c.last_summary = summary
            s.add(c)
            s.commit()
