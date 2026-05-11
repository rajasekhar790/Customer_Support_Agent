"""Tool policy, RBAC, and a guarded executor with HITL approval support."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import structlog
from sqlmodel import select
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from db import get_session
from audit import logger as audit
from api.models import Approval

log = structlog.get_logger(__name__)


# ---------- Policy ----------

@dataclass
class ToolPolicy:
    name: str
    requires_verification: bool = False
    requires_approval: bool = False
    allowed_roles: tuple[str, ...] = ("customer",)  # who can be the *subject* of this tool
    side_effects: bool = False
    description: str = ""


@dataclass
class ToolError:
    """Returned to the LLM (not raised) so the model can react gracefully."""
    tool: str
    code: str  # rbac | verification | approval_rejected | transient | invalid_args | unavailable
    message: str

    def to_json(self) -> str:
        return json.dumps({"error": True, "tool": self.tool, "code": self.code, "message": self.message})


@dataclass
class ToolPending:
    """Sentinel returned when an approval has been queued — graph should pause."""
    tool: str
    approval_id: int


# ---------- Approval queue ----------

def create_approval(conversation_id: str, tool_name: str, args: dict[str, Any], rationale: str) -> Approval:
    appr = Approval(
        conversation_id=conversation_id,
        tool_name=tool_name,
        args_json=json.dumps(args, default=str),
        rationale=rationale,
    )
    with get_session() as s:
        s.add(appr)
        s.commit()
        s.refresh(appr)
    audit.record(
        conversation_id=conversation_id,
        actor="agent",
        action=f"approval.requested:{tool_name}",
        args=args,
        approval_id=appr.id,
    )
    return appr


def get_approval(approval_id: int) -> Optional[Approval]:
    with get_session() as s:
        return s.get(Approval, approval_id)


def list_pending_approvals() -> list[Approval]:
    with get_session() as s:
        return list(s.exec(select(Approval).where(Approval.status == "pending").order_by(Approval.created_at)))


# ---------- Execution context ----------

@dataclass
class ExecContext:
    conversation_id: str
    customer_id: Optional[str]
    verified: bool
    role: str = "customer"  # customer | agent | admin
    # Mapping of pre-approved approval IDs that have been resolved this turn.
    approved_ids: set[int] = field(default_factory=set)


# ---------- Guarded executor ----------

_TRANSIENT_EXCEPTIONS: tuple[type[Exception], ...] = ()  # set on import below to avoid circular


def _bind_transient_exceptions() -> None:
    global _TRANSIENT_EXCEPTIONS
    from services.crm import CRMError
    from services.billing import BillingError
    from services.ticketing import TicketingError
    _TRANSIENT_EXCEPTIONS = (CRMError, BillingError, TicketingError)


_bind_transient_exceptions()


def _retrying_call(fn: Callable[..., Any], *args, **kwargs) -> Any:
    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.05, max=0.5),
        retry=retry_if_exception_type(_TRANSIENT_EXCEPTIONS),
    )
    def _inner() -> Any:
        return fn(*args, **kwargs)

    return _inner()


def execute(
    *,
    policy: ToolPolicy,
    fn: Callable[..., Any],
    args: dict[str, Any],
    ctx: ExecContext,
    rationale: str = "",
    pending_approval_id: Optional[int] = None,
) -> Any:
    """Run a tool through RBAC → verification → approval → retry → audit.

    Returns either the tool result, a ``ToolError``, or a ``ToolPending`` sentinel
    (when the graph should pause and wait for human approval).
    """
    # 1. RBAC
    if ctx.role not in policy.allowed_roles and "agent" not in policy.allowed_roles:
        err = ToolError(policy.name, "rbac", f"Role '{ctx.role}' is not permitted to invoke '{policy.name}'.")
        audit.record(conversation_id=ctx.conversation_id, actor="agent", action=policy.name, args=args, result=err.__dict__, success=False)
        return err

    # 2. Identity verification
    if policy.requires_verification and not ctx.verified:
        err = ToolError(policy.name, "verification", "Customer identity must be verified before this action.")
        audit.record(conversation_id=ctx.conversation_id, actor="agent", action=policy.name, args=args, result=err.__dict__, success=False)
        return err

    # 3. Approval (HITL)
    if policy.requires_approval:
        if pending_approval_id is None:
            appr = create_approval(ctx.conversation_id, policy.name, args, rationale)
            return ToolPending(tool=policy.name, approval_id=appr.id)
        appr = get_approval(pending_approval_id)
        if not appr or appr.status != "approved":
            err = ToolError(policy.name, "approval_rejected", (appr.reviewer_note if appr else "Approval not found."))
            audit.record(conversation_id=ctx.conversation_id, actor="agent", action=policy.name, args=args, result=err.__dict__, success=False, approval_id=pending_approval_id)
            return err

    # 4. Execute with retry
    try:
        result = _retrying_call(fn, **args)
    except _TRANSIENT_EXCEPTIONS as e:
        err = ToolError(policy.name, "unavailable", f"{type(e).__name__}: {e}")
        audit.record(conversation_id=ctx.conversation_id, actor="agent", action=policy.name, args=args, result=err.__dict__, success=False)
        return err
    except (TypeError, ValueError) as e:
        err = ToolError(policy.name, "invalid_args", str(e))
        audit.record(conversation_id=ctx.conversation_id, actor="agent", action=policy.name, args=args, result=err.__dict__, success=False)
        return err

    # 5. Audit success
    audit.record(
        conversation_id=ctx.conversation_id,
        actor=f"agent{':' + ctx.role if ctx.role != 'customer' else ''}",
        action=policy.name,
        args=args,
        result=_safe_json(result),
        approval_id=pending_approval_id,
        success=True,
    )
    return result


def _safe_json(obj: Any) -> Any:
    """Best-effort serialization for audit log values."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return obj
    # SQLModel rows expose .model_dump()
    dump = getattr(obj, "model_dump", None)
    if callable(dump):
        return dump()
    return str(obj)
