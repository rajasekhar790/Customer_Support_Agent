"""Tool registry: typed callables, their policies, and lookups."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, Field

from agent.policy import ToolPolicy
from services import billing, crm, ticketing, telemetry
from kb import index as kb_index


# ---------- Pydantic input schemas (used both for LLM tool-call validation and runtime validation) ----------

class KBSearchInput(BaseModel):
    query: str = Field(..., description="Natural-language search query for the knowledge base.")
    k: int = Field(4, ge=1, le=8)


class CustomerLookupInput(BaseModel):
    customer_id: str | None = None
    email: str | None = None


class IssueVerificationInput(BaseModel):
    customer_id: str


class VerifyCodeInput(BaseModel):
    customer_id: str
    code: str


class CreateTicketInput(BaseModel):
    customer_id: str
    subject: str
    body: str
    priority: str = "normal"
    conversation_id: str | None = None
    status: str = "open"


class UpdateTicketInput(BaseModel):
    ticket_id: int
    status: str | None = None
    assignee: str | None = None
    priority: str | None = None


class GetSubscriptionInput(BaseModel):
    customer_id: str


class RefundInput(BaseModel):
    customer_id: str
    amount_usd: float = Field(..., gt=0)
    reason: str


class CancelInput(BaseModel):
    customer_id: str


class StatusInput(BaseModel):
    component: str | None = None


# ---------- Tool registration ----------

@dataclass
class Tool:
    policy: ToolPolicy
    schema: type[BaseModel]
    fn: Callable[..., Any]


def _kb_search(query: str, k: int = 4) -> dict[str, Any]:
    hits = kb_index.search(query, k=k)
    return {
        "results": [
            {"id": h.doc.id, "title": h.doc.title, "category": h.doc.category, "score": round(h.score, 3), "snippet": h.snippet}
            for h in hits
        ]
    }


def _customer_lookup(customer_id: str | None = None, email: str | None = None) -> dict[str, Any] | None:
    c = crm.get_customer(customer_id) if customer_id else (crm.find_by_email(email) if email else None)
    if not c:
        return None
    return {"id": c.id, "email": c.email, "name": c.name, "plan": c.plan, "last_summary": c.last_summary}


def _issue_verification(customer_id: str) -> dict[str, Any]:
    code = crm.issue_verification_code(customer_id)
    # Code returned for the prototype; in production this would be sent via email and not surfaced.
    return {"sent": True, "demo_code": code}


def _verify_code(customer_id: str, code: str) -> dict[str, Any]:
    return {"verified": crm.verify_code(customer_id, code)}


def _create_ticket(**kwargs) -> dict[str, Any]:
    t = ticketing.create_ticket(**kwargs)
    return {"ticket_id": t.id, "status": t.status, "priority": t.priority}


def _update_ticket(ticket_id: int, **fields) -> dict[str, Any] | None:
    fields = {k: v for k, v in fields.items() if v is not None}
    t = ticketing.update_ticket(ticket_id, **fields)
    if not t:
        return None
    return {"ticket_id": t.id, "status": t.status, "priority": t.priority, "assignee": t.assignee}


def _get_subscription(customer_id: str) -> dict[str, Any] | None:
    sub = billing.get_subscription(customer_id)
    if not sub:
        return None
    eligible, reason = billing.is_refund_eligible(customer_id)
    return {
        "plan": sub.plan,
        "status": sub.status,
        "monthly_price_usd": sub.monthly_price_usd,
        "last_charged_at": sub.last_charged_at.isoformat(),
        "refund_eligible": eligible,
        "refund_eligibility_reason": reason,
    }


def _refund(customer_id: str, amount_usd: float, reason: str) -> dict[str, Any]:
    rec = billing.issue_refund(customer_id, amount_usd, reason)
    return {"refund_id": rec.id, "customer_id": rec.customer_id, "amount_usd": rec.amount_usd}


def _cancel(customer_id: str) -> dict[str, Any] | None:
    sub = billing.cancel_subscription(customer_id)
    if not sub:
        return None
    return {"customer_id": sub.customer_id, "status": sub.status, "canceled_at": sub.canceled_at.isoformat() if sub.canceled_at else None}


def _status(component: str | None = None) -> dict[str, Any]:
    return telemetry.get_status(component)


REGISTRY: dict[str, Tool] = {
    "kb_search": Tool(
        policy=ToolPolicy(
            name="kb_search",
            allowed_roles=("customer", "agent", "admin"),
            description="Search the knowledge base for policies, troubleshooting, and product docs.",
        ),
        schema=KBSearchInput,
        fn=_kb_search,
    ),
    "customer_lookup": Tool(
        policy=ToolPolicy(
            name="customer_lookup",
            allowed_roles=("agent", "admin"),
            description="Fetch customer profile by id or email.",
        ),
        schema=CustomerLookupInput,
        fn=_customer_lookup,
    ),
    "issue_verification": Tool(
        policy=ToolPolicy(
            name="issue_verification",
            allowed_roles=("agent", "admin"),
            description="Send a one-time verification code to the customer's email.",
        ),
        schema=IssueVerificationInput,
        fn=_issue_verification,
    ),
    "verify_code": Tool(
        policy=ToolPolicy(
            name="verify_code",
            allowed_roles=("agent", "admin"),
            description="Validate a one-time code provided by the customer.",
        ),
        schema=VerifyCodeInput,
        fn=_verify_code,
    ),
    "create_ticket": Tool(
        policy=ToolPolicy(
            name="create_ticket",
            allowed_roles=("agent", "admin"),
            side_effects=True,
            description="Create a support ticket.",
        ),
        schema=CreateTicketInput,
        fn=_create_ticket,
    ),
    "update_ticket": Tool(
        policy=ToolPolicy(
            name="update_ticket",
            allowed_roles=("agent", "admin"),
            side_effects=True,
            description="Update a ticket (status, priority, assignee).",
        ),
        schema=UpdateTicketInput,
        fn=_update_ticket,
    ),
    "get_subscription": Tool(
        policy=ToolPolicy(
            name="get_subscription",
            requires_verification=True,
            allowed_roles=("agent", "admin"),
            description="Read a customer's subscription and refund eligibility.",
        ),
        schema=GetSubscriptionInput,
        fn=_get_subscription,
    ),
    "issue_refund": Tool(
        policy=ToolPolicy(
            name="issue_refund",
            requires_verification=True,
            requires_approval=True,
            side_effects=True,
            allowed_roles=("agent", "admin"),
            description="Issue a refund to the customer. Requires identity verification and human approval.",
        ),
        schema=RefundInput,
        fn=_refund,
    ),
    "cancel_subscription": Tool(
        policy=ToolPolicy(
            name="cancel_subscription",
            requires_verification=True,
            requires_approval=True,
            side_effects=True,
            allowed_roles=("agent", "admin"),
            description="Cancel a customer's subscription. Requires verification and human approval.",
        ),
        schema=CancelInput,
        fn=_cancel,
    ),
    "get_status": Tool(
        policy=ToolPolicy(
            name="get_status",
            allowed_roles=("customer", "agent", "admin"),
            description="Read product telemetry / component status.",
        ),
        schema=StatusInput,
        fn=_status,
    ),
}


def get(name: str) -> Tool | None:
    return REGISTRY.get(name)


def names() -> list[str]:
    return list(REGISTRY.keys())


def schema_for_llm() -> list[dict[str, Any]]:
    """JSON-schema descriptors for binding to Anthropic / LangChain tool use."""
    out = []
    for name, tool in REGISTRY.items():
        out.append({
            "name": name,
            "description": tool.policy.description,
            "input_schema": tool.schema.model_json_schema(),
        })
    return out
