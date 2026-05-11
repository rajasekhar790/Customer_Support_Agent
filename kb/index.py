"""Lightweight TF-IDF-based KB search.

Trade-off: a real deployment would use an embedding vector store (e.g., Chroma).
For the prototype, a transparent TF-IDF cosine search keeps things deterministic,
fast for tests, and easy to debug. The interface (`search`) is identical so we
can swap implementations later.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

KB_DIR = Path(__file__).parent / "docs"

_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)
_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]+")


@dataclass
class KBDoc:
    id: str
    title: str
    category: str
    body: str
    path: str


@dataclass
class KBHit:
    doc: KBDoc
    score: float
    snippet: str


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def _parse(path: Path) -> KBDoc:
    raw = path.read_text(encoding="utf-8")
    m = _FRONTMATTER_RE.match(raw)
    meta = {}
    body = raw
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
        body = raw[m.end():]
    return KBDoc(
        id=meta.get("id", path.stem),
        title=meta.get("title", path.stem),
        category=meta.get("category", "general"),
        body=body.strip(),
        path=str(path),
    )


class KBIndex:
    def __init__(self, docs: Iterable[KBDoc]):
        self.docs = list(docs)
        self._tf: list[dict[str, int]] = []
        df: dict[str, int] = {}
        for d in self.docs:
            tokens = _tokenize(d.title + " " + d.body)
            counts: dict[str, int] = {}
            for t in tokens:
                counts[t] = counts.get(t, 0) + 1
            self._tf.append(counts)
            for t in counts:
                df[t] = df.get(t, 0) + 1
        n = max(len(self.docs), 1)
        self._idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}

    def _vec(self, counts: dict[str, int]) -> dict[str, float]:
        return {t: c * self._idf.get(t, 0.0) for t, c in counts.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        common = set(a) & set(b)
        dot = sum(a[t] * b[t] for t in common)
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / (na * nb) if na and nb else 0.0

    def search(self, query: str, k: int = 4, min_score: float = 0.05) -> list[KBHit]:
        q_counts: dict[str, int] = {}
        for t in _tokenize(query):
            q_counts[t] = q_counts.get(t, 0) + 1
        q_vec = self._vec(q_counts)
        scored: list[tuple[float, int]] = []
        for i, tf in enumerate(self._tf):
            score = self._cosine(q_vec, self._vec(tf))
            if score >= min_score:
                scored.append((score, i))
        scored.sort(key=lambda x: x[0], reverse=True)
        hits: list[KBHit] = []
        for score, i in scored[:k]:
            doc = self.docs[i]
            hits.append(KBHit(doc=doc, score=score, snippet=_snippet(doc.body, query)))
        return hits


def _snippet(body: str, query: str, width: int = 240) -> str:
    q_tokens = set(_tokenize(query))
    lines = [ln for ln in body.splitlines() if ln.strip()]
    best, best_score = None, -1
    for ln in lines:
        s = sum(1 for t in _tokenize(ln) if t in q_tokens)
        if s > best_score:
            best, best_score = ln, s
    if not best:
        best = lines[0] if lines else body
    return best[:width].strip()


def load_index(kb_dir: Path = KB_DIR) -> KBIndex:
    docs = [_parse(p) for p in sorted(kb_dir.glob("*.md"))]
    return KBIndex(docs)


# Module-level singleton — cheap to build for the prototype's small corpus.
_INDEX: KBIndex | None = None


def index() -> KBIndex:
    global _INDEX
    if _INDEX is None:
        _INDEX = load_index()
    return _INDEX


def search(query: str, k: int = 4) -> list[KBHit]:
    return index().search(query, k=k)
