"""Thin Anthropic LLM client with a hookable callable for tests.

Tests can replace ``llm.complete`` with a stub returning canned responses.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Optional

from settings import settings

# Lazy client import so tests that don't hit the network don't need the key.
_client = None


def _get_client():
    global _client
    if _client is None:
        from anthropic import Anthropic  # local import
        _client = Anthropic(api_key=settings.anthropic_api_key)
    return _client


def _real_complete(*, model: str, system: str, messages: list[dict[str, Any]], max_tokens: int = 1024) -> str:
    resp = _get_client().messages.create(
        model=model,
        system=system,
        messages=messages,
        max_tokens=max_tokens,
    )
    # Concatenate text content blocks.
    return "".join(block.text for block in resp.content if getattr(block, "type", None) == "text")


# Module-level callable; tests monkey-patch this.
complete: Callable[..., str] = _real_complete


_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def complete_json(*, model: str, system: str, messages: list[dict[str, Any]], max_tokens: int = 1024) -> dict[str, Any]:
    """Call the LLM and parse a JSON object from its response, tolerating prose."""
    text = complete(model=model, system=system, messages=messages, max_tokens=max_tokens)
    return _parse_json(text)


def _parse_json(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = _JSON_RE.search(text)
        if not m:
            raise
        return json.loads(m.group(0))
