"""FastAPI application: chat (SSE-style), email webhook, review console, approvals."""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from sqlmodel import select

from agent.graph import run_turn
from agent.policy import (
    ExecContext,
    create_approval,
    execute as policy_execute,
    list_pending_approvals,
)
from api import session as session_store
from api.models import Approval, EmailOutbox, ConversationLog
from audit import logger as audit
from db import get_session, init_db
from services import billing, crm
from tools import registry as tools_registry

BASE = Path(__file__).parent.parent
templates = Jinja2Templates(directory=str(BASE / "console" / "templates"))

app = FastAPI(title="AcmeCloud Support Agent")


@app.on_event("startup")
def _startup() -> None:
    init_db()
    crm.seed_demo_data()
    billing.seed_demo_data()


app.mount("/static", StaticFiles(directory=str(BASE / "console" / "static")), name="static")


# ============================================================================
# Chat
# ============================================================================

class ChatRequest(BaseModel):
    conversation_id: Optional[str] = None
    customer_id: Optional[str] = None
    message: str
    role: str = "customer"


@app.post("/chat")
def chat(req: ChatRequest, x_agent_role: Optional[str] = Header(default=None)) -> JSONResponse:
    """Non-streaming chat endpoint (also useful for tests)."""
    convo_id = req.conversation_id or f"conv_{uuid.uuid4().hex[:10]}"
    role = x_agent_role or req.role
    prior = session_store.get(convo_id)
    session_store.append_message(convo_id, "user", req.message, channel="chat")
    state = run_turn(
        conversation_id=convo_id,
        user_message=req.message,
        channel="chat",
        customer_id=req.customer_id or (prior or {}).get("customer_id"),
        role=role,
        prior_state=prior,
    )
    session_store.save(convo_id, state)
    response_text = state.get("response") or ""
    session_store.append_message(convo_id, "assistant", response_text, channel="chat")
    return JSONResponse({
        "conversation_id": convo_id,
        "response": response_text,
        "intent": state.get("intent"),
        "pending_approval": state.get("pending_approval"),
        "verified": state.get("verified", False),
    })


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest, x_agent_role: Optional[str] = Header(default=None)) -> StreamingResponse:
    """Server-Sent-Events streaming of the chat response.

    For a strict <2s first-token target, the router (Haiku) runs first and emits a
    typing indicator immediately; the final response is then streamed token-by-token.
    For the prototype we approximate streaming by chunking the final response — a
    production deployment would stream tokens directly from the model.
    """
    convo_id = req.conversation_id or f"conv_{uuid.uuid4().hex[:10]}"
    role = x_agent_role or req.role

    async def gen():
        yield _sse({"type": "ack", "conversation_id": convo_id})
        # Run the (sync) graph in a worker thread to keep the event loop responsive.
        prior = session_store.get(convo_id)
        session_store.append_message(convo_id, "user", req.message, channel="chat")
        state = await asyncio.to_thread(
            run_turn,
            conversation_id=convo_id,
            user_message=req.message,
            channel="chat",
            customer_id=req.customer_id or (prior or {}).get("customer_id"),
            role=role,
            prior_state=prior,
        )
        session_store.save(convo_id, state)
        text = state.get("response") or ""
        session_store.append_message(convo_id, "assistant", text, channel="chat")
        # Chunk the response for a streaming feel
        for chunk in _chunks(text, 40):
            yield _sse({"type": "delta", "content": chunk})
            await asyncio.sleep(0.02)
        yield _sse({
            "type": "done",
            "pending_approval": state.get("pending_approval"),
            "intent": state.get("intent"),
        })

    return StreamingResponse(gen(), media_type="text/event-stream")


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def _chunks(s: str, n: int):
    for i in range(0, len(s), n):
        yield s[i:i + n]


# ============================================================================
# Email
# ============================================================================

class InboundEmail(BaseModel):
    from_addr: str = Field(..., alias="from")
    subject: str
    body: str
    message_id: Optional[str] = None

    class Config:
        populate_by_name = True


@app.post("/email/inbound")
def email_inbound(email: InboundEmail) -> JSONResponse:
    # Map inbound to a customer if we know them
    customer = crm.find_by_email(email.from_addr)
    convo_id = f"email_{uuid.uuid4().hex[:10]}"
    session_store.append_message(convo_id, "user", f"Subject: {email.subject}\n\n{email.body}", channel="email")
    state = run_turn(
        conversation_id=convo_id,
        user_message=f"{email.subject}\n\n{email.body}",
        channel="email",
        customer_id=customer.id if customer else None,
    )
    session_store.save(convo_id, state)
    reply = state.get("response") or "Thanks for your email — a teammate will follow up shortly."
    session_store.append_message(convo_id, "assistant", reply, channel="email")
    # Write to mocked outbox
    with get_session() as s:
        s.add(EmailOutbox(
            to_addr=email.from_addr,
            subject=f"Re: {email.subject}",
            body=reply,
            conversation_id=convo_id,
        ))
        s.commit()
    return JSONResponse({"conversation_id": convo_id, "reply_preview": reply[:200]})


# ============================================================================
# Review console
# ============================================================================

@app.get("/console", response_class=HTMLResponse)
def console_home(request: Request) -> HTMLResponse:
    return templates.TemplateResponse("approvals.html", {
        "request": request,
        "approvals": list_pending_approvals(),
    })


@app.get("/console/conversations/{conversation_id}", response_class=HTMLResponse)
def console_conversation(request: Request, conversation_id: str) -> HTMLResponse:
    msgs = session_store.transcript(conversation_id)
    audits = audit.list_for_conversation(conversation_id)
    return templates.TemplateResponse("conversation.html", {
        "request": request,
        "conversation_id": conversation_id,
        "messages": msgs,
        "audits": audits,
    })


class ApprovalDecision(BaseModel):
    reviewer_id: str
    reviewer_note: str | None = None


@app.get("/approvals")
def approvals_list() -> list[dict[str, Any]]:
    return [{
        "id": a.id, "conversation_id": a.conversation_id, "tool_name": a.tool_name,
        "args": json.loads(a.args_json), "rationale": a.rationale,
        "status": a.status, "created_at": a.created_at.isoformat(),
    } for a in list_pending_approvals()]


@app.post("/approvals/{approval_id}/approve")
def approve(approval_id: int, decision: ApprovalDecision) -> JSONResponse:
    return _decide(approval_id, "approved", decision)


@app.post("/approvals/{approval_id}/reject")
def reject(approval_id: int, decision: ApprovalDecision) -> JSONResponse:
    return _decide(approval_id, "rejected", decision)


def _decide(approval_id: int, status: str, decision: ApprovalDecision) -> JSONResponse:
    with get_session() as s:
        appr = s.get(Approval, approval_id)
        if not appr:
            raise HTTPException(404, "Approval not found")
        if appr.status != "pending":
            raise HTTPException(409, f"Approval already {appr.status}")
        appr.status = status
        appr.reviewer_id = decision.reviewer_id
        appr.reviewer_note = decision.reviewer_note
        appr.decided_at = datetime.utcnow()
        s.add(appr)
        s.commit()
        s.refresh(appr)

    audit.record(
        conversation_id=appr.conversation_id,
        actor=f"human:{decision.reviewer_id}",
        action=f"approval.{status}:{appr.tool_name}",
        args={"note": decision.reviewer_note},
        approval_id=appr.id,
    )

    if status == "approved":
        # Execute the approved tool now.
        tool = tools_registry.get(appr.tool_name)
        if not tool:
            return JSONResponse({"approval_id": appr.id, "status": status, "result": {"error": "tool gone"}})
        prior = session_store.get(appr.conversation_id) or {}
        ctx = ExecContext(
            conversation_id=appr.conversation_id,
            customer_id=prior.get("customer_id"),
            verified=prior.get("verified", True),  # approved sensitive actions imply verification
            role=prior.get("role", "agent"),
        )
        args = json.loads(appr.args_json)
        try:
            validated = tool.schema(**args).model_dump(exclude_none=True)
        except Exception as e:
            raise HTTPException(400, f"Stored approval args invalid: {e}")
        result = policy_execute(
            policy=tool.policy,
            fn=tool.fn,
            args=validated,
            ctx=ctx,
            rationale=appr.rationale,
            pending_approval_id=appr.id,
        )
        # Inject confirmation into the conversation and re-run a synthetic turn so the
        # agent crafts a user-facing reply explaining what happened.
        confirmation = (
            f"[approval_resolved tool={appr.tool_name} approver={decision.reviewer_id} "
            f"result={json.dumps(_jsonable(result), default=str)}] — Please draft a brief, "
            f"warm confirmation message to the customer."
        )
        prior["pending_approval"] = None
        state = run_turn(
            conversation_id=appr.conversation_id,
            user_message=confirmation,
            channel=prior.get("channel", "chat"),
            customer_id=prior.get("customer_id"),
            role="agent",
            prior_state=prior,
        )
        session_store.save(appr.conversation_id, state)
        session_store.append_message(appr.conversation_id, "assistant", state.get("response", ""), channel=prior.get("channel", "chat"))
        return JSONResponse({
            "approval_id": appr.id,
            "status": status,
            "tool_result": _jsonable(result),
            "agent_followup": state.get("response"),
        })

    # Rejected: post a polite message to the customer.
    prior = session_store.get(appr.conversation_id) or {}
    rejection_msg = (
        "Our reviewer wasn't able to approve that action. " +
        (f"Note from reviewer: {decision.reviewer_note}. " if decision.reviewer_note else "") +
        "I'll explore alternatives — would you like me to open a ticket so a teammate can look more closely?"
    )
    session_store.append_message(appr.conversation_id, "assistant", rejection_msg, channel=prior.get("channel", "chat"))
    prior["pending_approval"] = None
    session_store.save(appr.conversation_id, prior)
    return JSONResponse({"approval_id": appr.id, "status": status, "rejection_message": rejection_msg})


def _jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return obj
    dump = getattr(obj, "model_dump", None)
    if callable(dump):
        return dump()
    if hasattr(obj, "__dict__"):
        return obj.__dict__
    return str(obj)


# ============================================================================
# Diagnostics
# ============================================================================

@app.get("/healthz")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/email/outbox")
def email_outbox() -> list[dict[str, Any]]:
    with get_session() as s:
        rows = list(s.exec(select(EmailOutbox).order_by(EmailOutbox.created_at.desc())))
        return [r.model_dump() for r in rows]
