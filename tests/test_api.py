"""Integration tests against the FastAPI app with FakeLLM."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(fake_llm):
    import api.main as main_mod
    import importlib
    importlib.reload(main_mod)
    with TestClient(main_mod.app) as c:
        yield c


def test_chat_endpoint_answer_kb(client, fake_llm):
    fake_llm.push({"intent": "answer_kb", "reason": "policy"})
    fake_llm.push("Refunds within 30 days [kb-refund-policy].")
    r = client.post("/chat", json={"message": "refund policy?"})
    assert r.status_code == 200
    body = r.json()
    assert body["conversation_id"].startswith("conv_")
    assert "[kb-refund-policy]" in body["response"]


def test_email_inbound_creates_outbox_entry(client, fake_llm):
    fake_llm.push({"intent": "answer_kb", "reason": "policy"})
    fake_llm.push("Refunds within 30 days [kb-refund-policy].")
    r = client.post("/email/inbound", json={
        "from": "alice@example.com",
        "subject": "Refund?",
        "body": "Can I get a refund?",
    })
    assert r.status_code == 200
    outbox = client.get("/email/outbox").json()
    assert outbox
    assert outbox[0]["to_addr"] == "alice@example.com"


def test_approval_flow_end_to_end(client, fake_llm):
    """Refund: planner proposes refund → approval queued → reviewer approves → tool executes."""
    # Turn 1 — refund request (assume customer already verified for brevity)
    fake_llm.push({"intent": "act", "reason": "refund"})
    fake_llm.push({
        "done": False, "tool": "issue_refund",
        "args": {"customer_id": "cust_001", "amount_usd": 49.0, "reason": "customer requested"},
        "rationale": "Customer within refund window.", "confidence": 0.95,
    })

    # First call: set up session as verified by directly poking session state via /chat path
    # easier: call chat with role=agent and pre-verified state — use a direct chat call then patch
    import api.session as session_store
    session_store.save("conv_test", {
        "messages": [], "customer_id": "cust_001", "verified": True, "role": "agent",
    })
    r = client.post("/chat", json={
        "conversation_id": "conv_test", "customer_id": "cust_001",
        "message": "Please refund last month.", "role": "agent",
    })
    body = r.json()
    assert body["pending_approval"], f"expected approval queued, got {body}"
    approval_id = body["pending_approval"]["approval_id"]

    # Approver: agent will craft follow-up; script that LLM call
    fake_llm.push({"intent": "answer_kb", "reason": "follow up"})
    fake_llm.push("Your refund of $49 has been issued [kb-refund-policy]. Anything else?")

    r2 = client.post(f"/approvals/{approval_id}/approve", json={"reviewer_id": "rev_1"})
    assert r2.status_code == 200
    payload = r2.json()
    assert payload["status"] == "approved"
    assert payload["tool_result"]["amount_usd"] == 49.0


def test_health(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
