"""LangGraph agent for AcmeCloud customer support.

State machine:

    START → intake → router → { retrieve→answer | plan_action→execute_tool | clarify | human_handoff } → respond → END

* ``execute_tool`` loops back to ``plan_action`` for multi-step actions (capped).
* Sensitive tools pause the graph: ``execute_tool`` returns with ``pending_approval`` set,
  the run terminates, and a reviewer must approve via the console before resuming.
"""
from __future__ import annotations

import json
from typing import Any

import structlog
from langgraph.graph import END, START, StateGraph

from agent import llm, prompts
from agent.policy import ExecContext, ToolError, ToolPending, execute as policy_execute
from agent.state import AgentState
from services import crm, ticketing
from settings import settings
from tools import registry as tools_registry

log = structlog.get_logger(__name__)


# ---------- helpers ----------

def _last_user_text(state: AgentState) -> str:
    for m in reversed(state.get("messages", [])):
        if (m.get("type") == "human") or (m.get("role") == "user"):
            return m.get("content") or ""
    return ""


def _llm_messages(state: AgentState) -> list[dict[str, Any]]:
    """Convert internal message dicts to Anthropic-format messages."""
    out = []
    for m in state.get("messages", []):
        role = m.get("role") or ("user" if m.get("type") == "human" else "assistant")
        if role not in ("user", "assistant"):
            continue
        out.append({"role": role, "content": m.get("content", "")})
    return out


def _customer_context(state: AgentState) -> str:
    cid = state.get("customer_id")
    if not cid:
        return "(no authenticated customer; treat as anonymous visitor)"
    c = crm.get_customer(cid)
    if not c:
        return f"(customer_id={cid} but no profile found)"
    bits = [f"id={c.id}", f"name={c.name}", f"plan={c.plan}", f"verified={state.get('verified', False)}"]
    if c.last_summary:
        bits.append(f"prior_summary={c.last_summary!r}")
    return "; ".join(bits)


# ---------- nodes ----------

def intake_node(state: AgentState) -> dict[str, Any]:
    """Normalize input and seed defaults."""
    updates: dict[str, Any] = {}
    updates.setdefault("verified", state.get("verified", False))
    updates.setdefault("role", state.get("role", "customer"))
    updates.setdefault("tool_calls_this_turn", 0)
    return updates


def router_node(state: AgentState) -> dict[str, Any]:
    user_text = _last_user_text(state)
    try:
        data = llm.complete_json(
            model=settings.router_model,
            system=prompts.ROUTER_SYSTEM,
            messages=[{"role": "user", "content": user_text}],
            max_tokens=200,
        )
        intent = data.get("intent")
        if intent not in {"answer_kb", "act", "clarify", "escalate"}:
            intent = "clarify"
    except Exception as e:
        log.warning("router.failed", error=str(e))
        intent = "escalate"
    return {"intent": intent}


def retrieve_node(state: AgentState) -> dict[str, Any]:
    user_text = _last_user_text(state)
    hits = tools_registry.get("kb_search").fn(query=user_text, k=4)["results"]
    return {"kb_hits": hits}


def answer_node(state: AgentState) -> dict[str, Any]:
    user_text = _last_user_text(state)
    hits = state.get("kb_hits", [])
    if not hits:
        return {
            "response": (
                "I'm not finding documentation that confidently answers that. "
                "Would you like me to open a ticket so a teammate can follow up?"
            ),
            "intent": "escalate",
        }
    kb_blocks = "\n\n".join(
        f"[{h['id']}] {h['title']} ({h['category']})\n{h['snippet']}"
        for h in hits
    )
    system = prompts.ANSWER_SYSTEM.format(
        customer_context=_customer_context(state),
        kb_context=kb_blocks,
    )
    text = llm.complete(
        model=settings.answer_model,
        system=system,
        messages=_llm_messages(state) or [{"role": "user", "content": user_text}],
        max_tokens=600,
    )
    # Guardrail: require at least one citation token like [kb_xxx]
    if not _has_citation(text, hits):
        log.warning("answer.no_citation", text=text)
        return {
            "response": (
                "I want to make sure I give you accurate info, and I couldn't ground my "
                "answer in our docs just now. Let me open a ticket so a teammate can help."
            ),
            "intent": "escalate",
        }
    return {"response": text}


def plan_action_node(state: AgentState) -> dict[str, Any]:
    if state.get("tool_calls_this_turn", 0) >= settings.max_tool_calls_per_turn:
        return {
            "plan": {"done": True, "final_message": (
                "I've done what I can on my side for now. Let me hand this to a teammate for the next step."
            )},
            "intent": "escalate",
        }

    tool_specs = json.dumps(
        [
            {"name": name, "description": t.policy.description, "schema": t.schema.model_json_schema()}
            for name, t in tools_registry.REGISTRY.items()
        ],
        indent=2,
    )
    system = prompts.PLANNER_SYSTEM.format(
        tool_specs=tool_specs,
        customer_context=_customer_context(state),
        verified=state.get("verified", False),
    )
    try:
        plan = llm.complete_json(
            model=settings.planner_model,
            system=system,
            messages=_llm_messages(state),
            max_tokens=600,
        )
    except Exception as e:
        log.warning("planner.failed", error=str(e))
        return {"plan": None, "intent": "escalate"}

    # Confidence gate for *non-sensitive* writes (sensitive ones already require approval).
    if not plan.get("done"):
        conf = float(plan.get("confidence", 1.0))
        tool = tools_registry.get(plan.get("tool", ""))
        if not tool:
            return {"plan": None, "intent": "escalate"}
        if conf < settings.confidence_threshold and tool.policy.side_effects and not tool.policy.requires_approval:
            # Auto-escalate low-confidence side-effecting actions.
            return {"plan": None, "intent": "escalate", "escalation_reason": f"Low confidence ({conf:.2f}) for {tool.policy.name}"}
    return {"plan": plan}


def execute_tool_node(state: AgentState) -> dict[str, Any]:
    plan = state.get("plan") or {}
    if plan.get("done"):
        return {"response": plan.get("final_message", "Anything else I can help with?")}

    name = plan.get("tool")
    args = plan.get("args") or {}
    tool = tools_registry.get(name) if name else None
    if not tool:
        return {"intent": "escalate", "escalation_reason": f"Unknown tool: {name}"}

    # Validate args
    try:
        validated = tool.schema(**args).model_dump(exclude_none=True)
    except Exception as e:
        return {
            "messages": [{"role": "user", "content": f"[tool_error: invalid_args for {name}: {e}]"}],
            "tool_calls_this_turn": state.get("tool_calls_this_turn", 0) + 1,
        }

    ctx = ExecContext(
        conversation_id=state.get("conversation_id", "unknown"),
        customer_id=state.get("customer_id"),
        verified=state.get("verified", False),
        role=state.get("role", "customer"),
    )
    pending = state.get("pending_approval") or {}
    pending_id = pending.get("approval_id") if pending.get("tool") == name else None

    result = policy_execute(
        policy=tool.policy,
        fn=tool.fn,
        args=validated,
        ctx=ctx,
        rationale=plan.get("rationale", ""),
        pending_approval_id=pending_id,
    )

    counter = state.get("tool_calls_this_turn", 0) + 1

    if isinstance(result, ToolPending):
        # Pause: queue an approval, end the run politely.
        return {
            "pending_approval": {
                "approval_id": result.approval_id,
                "tool": name,
                "args": validated,
                "rationale": plan.get("rationale", ""),
            },
            "response": (
                "Thanks — that action needs a quick review from one of our specialists. "
                "I've queued it and you'll hear back shortly."
            ),
            "tool_calls_this_turn": counter,
        }

    if isinstance(result, ToolError):
        # Surface the error back to the planner as a synthetic tool message.
        msg = {"role": "user", "content": f"[tool_error: {result.code} from {name}: {result.message}]"}
        return {
            "messages": [msg],
            "tool_calls_this_turn": counter,
            "pending_approval": None,
        }

    # Verification side effect: mark the session verified on a successful verify_code.
    updates: dict[str, Any] = {
        "messages": [{"role": "user", "content": f"[tool_result: {name} → {json.dumps(result, default=str)}]"}],
        "tool_calls_this_turn": counter,
        "pending_approval": None,
    }
    if name == "verify_code" and isinstance(result, dict) and result.get("verified"):
        updates["verified"] = True
    return updates


def human_handoff_node(state: AgentState) -> dict[str, Any]:
    cid = state.get("customer_id") or "anonymous"
    reason = state.get("escalation_reason") or "Customer requested human assistance or topic outside agent scope."
    transcript = "\n".join(
        f"{m.get('role','user')}: {m.get('content','')[:500]}"
        for m in state.get("messages", [])[-10:]
    )
    try:
        ticket = ticketing.create_ticket(
            customer_id=cid,
            subject="Escalation from AI support agent",
            body=f"Reason: {reason}\n\nLast turns:\n{transcript}",
            priority="high",
            conversation_id=state.get("conversation_id"),
            status="awaiting_human",
        )
        return {"response": prompts.ESCALATION_REPLY.format(ticket_id=ticket.id)}
    except Exception as e:
        log.error("handoff.ticket_failed", error=str(e))
        return {"response": (
            "I'm connecting you with a human teammate. There was a brief hiccup creating your ticket; "
            "they'll still see this conversation."
        )}


def clarify_node(state: AgentState) -> dict[str, Any]:
    """Generate a short clarifying question."""
    user_text = _last_user_text(state)
    system = (
        "You are AcmeCloud Support. The user's message is ambiguous. "
        "Ask ONE concise clarifying question (1-2 sentences). Do not give an answer."
    )
    try:
        text = llm.complete(
            model=settings.router_model,
            system=system,
            messages=[{"role": "user", "content": user_text}],
            max_tokens=120,
        )
    except Exception:
        text = "Could you share a bit more detail so I can help — for example, the account email or what you're trying to do?"
    return {"response": text.strip()}


def respond_node(state: AgentState) -> dict[str, Any]:
    """Terminal node: append the agent reply to messages if not already present."""
    response = state.get("response") or "I'm here — could you share more about what you need?"
    return {"messages": [{"role": "assistant", "content": response}]}


# ---------- routing ----------

def _has_citation(text: str, hits: list[dict[str, Any]]) -> bool:
    ids = {h["id"] for h in hits}
    return any(f"[{i}]" in text for i in ids)


def _route_after_router(state: AgentState) -> str:
    intent = state.get("intent", "clarify")
    return {
        "answer_kb": "retrieve",
        "act": "plan_action",
        "clarify": "clarify",
        "escalate": "human_handoff",
    }.get(intent, "clarify")


def _route_after_plan(state: AgentState) -> str:
    plan = state.get("plan")
    if plan is None:
        # Planner failed or escalated
        return "human_handoff" if state.get("intent") == "escalate" else "respond"
    if plan.get("done"):
        return "execute_tool"  # done-path also flows through execute_tool which just sets response
    return "execute_tool"


def _route_after_exec(state: AgentState) -> str:
    if state.get("pending_approval"):
        return "respond"  # pause point — graph ends after this turn
    if state.get("response"):
        return "respond"
    if state.get("tool_calls_this_turn", 0) >= settings.max_tool_calls_per_turn:
        return "human_handoff"
    return "plan_action"


def _route_after_answer(state: AgentState) -> str:
    return "human_handoff" if state.get("intent") == "escalate" else "respond"


# ---------- assembly ----------

def build_graph():
    g: StateGraph = StateGraph(AgentState)
    g.add_node("intake", intake_node)
    g.add_node("router", router_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("answer", answer_node)
    g.add_node("plan_action", plan_action_node)
    g.add_node("execute_tool", execute_tool_node)
    g.add_node("clarify", clarify_node)
    g.add_node("human_handoff", human_handoff_node)
    g.add_node("respond", respond_node)

    g.add_edge(START, "intake")
    g.add_edge("intake", "router")
    g.add_conditional_edges("router", _route_after_router,
                            {"retrieve": "retrieve", "plan_action": "plan_action",
                             "clarify": "clarify", "human_handoff": "human_handoff"})
    g.add_edge("retrieve", "answer")
    g.add_conditional_edges("answer", _route_after_answer,
                            {"respond": "respond", "human_handoff": "human_handoff"})
    g.add_conditional_edges("plan_action", _route_after_plan,
                            {"execute_tool": "execute_tool", "human_handoff": "human_handoff",
                             "respond": "respond"})
    g.add_conditional_edges("execute_tool", _route_after_exec,
                            {"plan_action": "plan_action", "respond": "respond",
                             "human_handoff": "human_handoff"})
    g.add_edge("clarify", "respond")
    g.add_edge("human_handoff", "respond")
    g.add_edge("respond", END)

    return g.compile()


# Single shared compiled graph.
_GRAPH = None


def graph():
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build_graph()
    return _GRAPH


def run_turn(*, conversation_id: str, user_message: str, channel: str = "chat",
             customer_id: str | None = None, role: str = "customer",
             prior_state: AgentState | None = None) -> AgentState:
    """Run a single turn synchronously and return final state."""
    initial: AgentState = dict(prior_state or {})  # type: ignore
    initial.setdefault("messages", [])
    initial["messages"].append({"role": "user", "content": user_message})
    initial["conversation_id"] = conversation_id
    initial["channel"] = channel  # type: ignore
    if customer_id is not None:
        initial["customer_id"] = customer_id
    initial["role"] = role  # type: ignore
    # Clear last-turn ephemeral fields
    initial["response"] = None
    initial["intent"] = initial.get("intent")  # keep
    initial["tool_calls_this_turn"] = 0
    return graph().invoke(initial)
