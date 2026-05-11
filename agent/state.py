"""Agent state used by the LangGraph state machine."""
from __future__ import annotations

from typing import Annotated, Any, Literal, Optional, TypedDict

from langgraph.graph.message import add_messages


class PendingApproval(TypedDict, total=False):
    approval_id: int
    tool: str
    args: dict[str, Any]
    rationale: str


class AgentState(TypedDict, total=False):
    # Conversation
    messages: Annotated[list[dict[str, Any]], add_messages]
    conversation_id: str
    channel: Literal["chat", "email"]

    # Customer / auth
    customer_id: Optional[str]
    verified: bool
    role: Literal["customer", "agent", "admin"]

    # Router output
    intent: Literal["answer_kb", "act", "clarify", "escalate"]

    # Retrieval results (for answer node)
    kb_hits: list[dict[str, Any]]

    # Pending tool call (planner output)
    plan: Optional[dict[str, Any]]  # {"tool": str, "args": dict, "rationale": str, "confidence": float}

    # HITL
    pending_approval: Optional[PendingApproval]

    # Loop control
    tool_calls_this_turn: int

    # Final escalation
    escalation_reason: Optional[str]

    # Final response text (for non-streaming callers / email)
    response: Optional[str]
