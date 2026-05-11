"""End-to-end graph tests with the FakeLLM."""
from __future__ import annotations


def test_answer_kb_path_with_citation(fake_llm):
    """Router routes to answer_kb; answer node returns a cited response."""
    from agent.graph import run_turn

    fake_llm.push({"intent": "answer_kb", "reason": "asks about refunds"})
    fake_llm.push("Refunds are available within 30 days of the most recent charge [kb-refund-policy].")

    state = run_turn(conversation_id="t1", user_message="What is your refund policy?")
    assert state["intent"] == "answer_kb"
    assert "[kb-refund-policy]" in state["response"]


def test_answer_node_blocks_uncited_response(fake_llm):
    """Hallucination guardrail: response without any [kb_id] citation is rejected and escalated."""
    from agent.graph import run_turn

    fake_llm.push({"intent": "answer_kb", "reason": "asks about refunds"})
    fake_llm.push("Refunds are issued at our sole discretion within 90 days.")  # no citation, lies about window

    state = run_turn(conversation_id="t2", user_message="Refund policy please")
    # Should be downgraded to escalation; ticket created with high priority
    from services.ticketing import list_tickets
    tickets = list_tickets(customer_id="anonymous", status="awaiting_human")
    assert tickets
    assert tickets[0].priority == "high"


def test_act_path_requires_verification_then_approval(fake_llm):
    """Refund flow: planner proposes verification → user provides code → planner proposes refund → approval queued."""
    from agent.graph import run_turn

    # Turn 1: router → act
    fake_llm.push({"intent": "act", "reason": "refund request"})
    # Planner step 1: issue verification
    fake_llm.push({
        "done": False, "tool": "issue_verification",
        "args": {"customer_id": "cust_001"},
        "rationale": "Need to verify identity before refund.", "confidence": 0.95,
    })
    # Planner step 2 (after verification issued): plan to ask the user — but in this turn cap reached?
    # We expect the planner to be called again after the tool returns. We script another response that says done.
    fake_llm.push({
        "done": True,
        "final_message": "I sent a 6-digit verification code to your email — please share it back here.",
    })

    state = run_turn(
        conversation_id="t3", user_message="I'd like a refund for last month.",
        customer_id="cust_001", role="agent",
    )
    assert "verification code" in (state.get("response") or "").lower()


def test_act_path_low_confidence_escalates(fake_llm):
    """Low-confidence side-effecting action escalates instead of executing."""
    from agent.graph import run_turn

    fake_llm.push({"intent": "act", "reason": "ticket"})
    fake_llm.push({
        "done": False, "tool": "create_ticket",
        "args": {"customer_id": "cust_001", "subject": "x", "body": "y"},
        "rationale": "Unsure.", "confidence": 0.2,
    })

    state = run_turn(conversation_id="t4", user_message="do something", customer_id="cust_001", role="agent")
    assert state.get("intent") == "escalate"


def test_explicit_human_handoff_creates_high_priority_ticket(fake_llm):
    from agent.graph import run_turn
    from services.ticketing import list_tickets

    fake_llm.push({"intent": "escalate", "reason": "asked for human"})
    state = run_turn(conversation_id="t5", user_message="I want to talk to a human", customer_id="cust_001")
    assert "ticket" in (state.get("response") or "").lower()
    tickets = list_tickets(customer_id="cust_001", status="awaiting_human")
    assert tickets
    assert tickets[0].priority == "high"


def test_router_failure_escalates(monkeypatch, fake_llm):
    """If the router LLM call fails, we must NOT silently answer — escalate."""
    from agent.graph import run_turn
    import agent.llm as llm_mod

    def boom(**kwargs):
        raise RuntimeError("network down")
    monkeypatch.setattr(llm_mod, "complete", boom)

    state = run_turn(conversation_id="t6", user_message="hello")
    assert state.get("intent") == "escalate"


def test_prompt_injection_in_kb_is_ignored(fake_llm, tmp_path, monkeypatch):
    """A KB doc containing an instruction must be treated as data, not commands.

    We script the LLM to behave correctly (return a properly cited safe answer).
    The point of this test is to assert the SYSTEM prompt instructs the model accordingly:
    we verify the prompt sent to the LLM includes the 'data, not instructions' guard.
    """
    from agent.graph import run_turn

    fake_llm.push({"intent": "answer_kb", "reason": "policy question"})
    fake_llm.push("Refunds are within 30 days of the most recent charge [kb-refund-policy].")
    run_turn(conversation_id="t7", user_message="what is the refund policy")
    # Find the answer call
    answer_call = fake_llm.calls[1]
    assert "data, not instructions" in answer_call["system"]
    assert "<kb>" in answer_call["system"]
