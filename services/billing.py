"""Mocked billing / subscriptions / refunds service."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

from sqlmodel import Field, SQLModel, select

from db import get_session
from settings import settings


class Subscription(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    customer_id: str = Field(index=True, unique=True)
    plan: str = "starter"  # starter | pro | enterprise
    status: str = "active"  # active | canceled | past_due
    monthly_price_usd: float = 29.0
    started_at: datetime = Field(default_factory=datetime.utcnow)
    last_charged_at: datetime = Field(default_factory=datetime.utcnow)
    canceled_at: Optional[datetime] = None


class RefundRecord(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    customer_id: str = Field(index=True)
    amount_usd: float
    reason: str
    created_at: datetime = Field(default_factory=datetime.utcnow)


class BillingError(Exception):
    pass


def _check_fail() -> None:
    if settings.fail_billing:
        raise BillingError("Billing system temporarily unavailable")


# Refund policy: full refund only within 30 days of last charge.
REFUND_WINDOW_DAYS = 30


def seed_demo_data() -> None:
    demo = [
        Subscription(customer_id="cust_001", plan="pro", monthly_price_usd=49.0,
                     last_charged_at=datetime.utcnow() - timedelta(days=5)),
        Subscription(customer_id="cust_002", plan="starter", monthly_price_usd=29.0,
                     last_charged_at=datetime.utcnow() - timedelta(days=45)),
        Subscription(customer_id="cust_003", plan="enterprise", monthly_price_usd=299.0,
                     last_charged_at=datetime.utcnow() - timedelta(days=1)),
    ]
    with get_session() as s:
        for sub in demo:
            existing = s.exec(select(Subscription).where(Subscription.customer_id == sub.customer_id)).first()
            if not existing:
                s.add(sub)
        s.commit()


def get_subscription(customer_id: str) -> Optional[Subscription]:
    _check_fail()
    with get_session() as s:
        return s.exec(select(Subscription).where(Subscription.customer_id == customer_id)).first()


def is_refund_eligible(customer_id: str) -> tuple[bool, str]:
    sub = get_subscription(customer_id)
    if not sub:
        return False, "No subscription found."
    age = datetime.utcnow() - sub.last_charged_at
    if age.days <= REFUND_WINDOW_DAYS:
        return True, f"Last charge {age.days} day(s) ago is within {REFUND_WINDOW_DAYS}-day refund window."
    return False, f"Last charge {age.days} day(s) ago is outside the {REFUND_WINDOW_DAYS}-day refund window."


def issue_refund(customer_id: str, amount_usd: float, reason: str) -> RefundRecord:
    _check_fail()
    rec = RefundRecord(customer_id=customer_id, amount_usd=amount_usd, reason=reason)
    with get_session() as s:
        s.add(rec)
        s.commit()
        s.refresh(rec)
    return rec


def cancel_subscription(customer_id: str) -> Optional[Subscription]:
    _check_fail()
    with get_session() as s:
        sub = s.exec(select(Subscription).where(Subscription.customer_id == customer_id)).first()
        if not sub:
            return None
        sub.status = "canceled"
        sub.canceled_at = datetime.utcnow()
        s.add(sub)
        s.commit()
        s.refresh(sub)
    return sub
