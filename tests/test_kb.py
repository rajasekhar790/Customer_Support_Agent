"""Unit tests for the KB index and search."""
from __future__ import annotations


def test_kb_search_finds_refund_policy():
    from kb.index import search
    hits = search("how do refunds work", k=3)
    assert hits
    assert hits[0].doc.id == "kb-refund-policy"


def test_kb_search_finds_password_reset():
    from kb.index import search
    hits = search("I forgot my password", k=3)
    assert any(h.doc.id == "kb-password-reset" for h in hits)


def test_kb_search_returns_empty_on_nonsense():
    from kb.index import search
    hits = search("zzzzqqqq xyzzy", k=3)
    assert hits == []
