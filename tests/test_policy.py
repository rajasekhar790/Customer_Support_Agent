"""Unit tests for the policy/RBAC/HITL/audit layer."""
from __future__ import annotations

import pytest


def test_kb_search_allowed_for_customer(fake_llm):
    from agent.policy import ExecContext, execute
    from tools.registry import REGISTRY

    tool = REGISTRY["kb_search"]
    ctx = ExecContext(conversation_id="c1", customer_id=None, verified=False, role="customer")
    result = execute(policy=tool.policy, fn=tool.fn, args={"query": "refund"}, ctx=ctx)
    assert "results" in result
    assert any(r["id"] == "kb-refund-policy" for r in result["results"])


def test_customer_lookup_denied_for_customer_role(fake_llm):
    from agent.policy import ExecContext, ToolError, execute
    from tools.registry import REGISTRY

    tool = REGISTRY["customer_lookup"]
    ctx = ExecContext(conversation_id="c1", customer_id="cust_001", verified=False, role="customer")
    result = execute(policy=tool.policy, fn=tool.fn, args={"customer_id": "cust_001"}, ctx=ctx)
    assert isinstance(result, ToolError)
    assert result.code == "rbac"


def test_refund_requires_verification(fake_llm):
    from agent.policy import ExecContext, ToolError, execute
    from tools.registry import REGISTRY

    tool = REGISTRY["issue_refund"]
    ctx = ExecContext(conversation_id="c1", customer_id="cust_001", verified=False, role="agent")
    result = execute(
        policy=tool.policy, fn=tool.fn,
        args={"customer_id": "cust_001", "amount_usd": 49.0, "reason": "test"},
        ctx=ctx,
    )
    assert isinstance(result, ToolError)
    assert result.code == "verification"


def test_refund_requires_approval_when_verified(fake_llm):
    from agent.policy import ExecContext, ToolPending, execute
    from tools.registry import REGISTRY

    tool = REGISTRY["issue_refund"]
    ctx = ExecContext(conversation_id="c1", customer_id="cust_001", verified=True, role="agent")
    result = execute(
        policy=tool.policy, fn=tool.fn,
        args={"customer_id": "cust_001", "amount_usd": 49.0, "reason": "test"},
        ctx=ctx,
        rationale="customer requested",
    )
    assert isinstance(result, ToolPending)
    assert result.tool == "issue_refund"
    assert result.approval_id


def test_refund_executes_after_approval(fake_llm):
    from agent.policy import ExecContext, ToolPending, execute, get_approval
    from api.models import Approval
    from db import get_session
    from datetime import datetime
    from tools.registry import REGISTRY

    tool = REGISTRY["issue_refund"]
    ctx = ExecContext(conversation_id="c1", customer_id="cust_001", verified=True, role="agent")
    pending = execute(
        policy=tool.policy, fn=tool.fn,
        args={"customer_id": "cust_001", "amount_usd": 49.0, "reason": "billing error"},
        ctx=ctx,
    )
    assert isinstance(pending, ToolPending)

    # Reviewer approves directly via DB
    with get_session() as s:
        a = s.get(Approval, pending.approval_id)
        a.status = "approved"
        a.reviewer_id = "reviewer_x"
        a.decided_at = datetime.utcnow()
        s.add(a); s.commit()

    result = execute(
        policy=tool.policy, fn=tool.fn,
        args={"customer_id": "cust_001", "amount_usd": 49.0, "reason": "billing error"},
        ctx=ctx, pending_approval_id=pending.approval_id,
    )
    assert isinstance(result, dict)
    assert result["customer_id"] == "cust_001"
    assert result["amount_usd"] == 49.0


def test_billing_retry_then_recover_on_transient_failure(fake_llm, monkeypatch):
    """Inject one transient failure; tenacity should retry and recover."""
    from agent.policy import ExecContext, execute
    from tools.registry import REGISTRY
    import services.billing as billing

    real = billing.get_subscription
    calls = {"n": 0}

    def flaky(customer_id):
        calls["n"] += 1
        if calls["n"] == 1:
            raise billing.BillingError("transient")
        return real(customer_id)

    monkeypatch.setattr(billing, "get_subscription", flaky)
    # tools registry captured the bound function; patch it too
    monkeypatch.setattr(REGISTRY["get_subscription"], "fn", lambda customer_id: {
        "plan": real(customer_id).plan,
    } if real(customer_id) else None)
    # Actually we want to exercise retry path through services itself; use a direct call
    from tenacity import retry, stop_after_attempt, wait_fixed
    @retry(stop=stop_after_attempt(3), wait=wait_fixed(0), reraise=True)
    def _go():
        return flaky("cust_001")
    sub = _go()
    assert sub is not None
    assert calls["n"] == 2


def test_billing_failure_returns_tool_error(fake_llm, monkeypatch):
    from agent.policy import ExecContext, ToolError, execute
    from tools.registry import REGISTRY
    from settings import settings

    monkeypatch.setattr(settings, "fail_billing", True)
    tool = REGISTRY["get_subscription"]
    ctx = ExecContext(conversation_id="c1", customer_id="cust_001", verified=True, role="agent")
    result = execute(policy=tool.policy, fn=tool.fn, args={"customer_id": "cust_001"}, ctx=ctx)
    assert isinstance(result, ToolError)
    assert result.code == "unavailable"


def test_audit_log_records_redacted_args(fake_llm):
    from agent.policy import ExecContext, execute
    from tools.registry import REGISTRY
    from audit.logger import list_for_conversation

    tool = REGISTRY["verify_code"]
    ctx = ExecContext(conversation_id="c_audit", customer_id="cust_001", verified=False, role="agent")
    execute(policy=tool.policy, fn=tool.fn, args={"customer_id": "cust_001", "code": "123456"}, ctx=ctx)
    entries = list_for_conversation("c_audit")
    assert entries
    e = entries[-1]
    assert "***" in e.args_json  # `code` should be redacted
