"""Okapi BM25 over small in-memory document sets (runbooks, wiki entries).

Implemented here rather than imported so the benchmark has no retrieval dependency
and ranking is fully deterministic (ties break on document id).

Tokens are lowercase alphanumeric runs *plus* hyphen/underscore compounds, so a
query for ``payments-api`` matches the whole name more strongly than its parts.
Without compounds, ``payments-api``, ``payment-api`` and ``payouts-api`` would share
the token ``api`` and differ only in one stem, which makes the near-miss trap a
property of the search engine rather than of the reader.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

_PART = re.compile(r"[a-z0-9]+")
_COMPOUND = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)+")


def tokenize(text: str) -> list[str]:
    low = text.lower()
    return _PART.findall(low) + _COMPOUND.findall(low)


class BM25Index:
    def __init__(self, docs: Sequence[tuple[str, str]], k1: float = 1.2, b: float = 0.75):
        self.ids = [doc_id for doc_id, _ in docs]
        self.k1, self.b = k1, b
        self._tf = [Counter(tokenize(text)) for _, text in docs]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avgdl = (sum(self._len) / len(self._len)) if self._len else 1.0
        df: Counter = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(docs)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        terms = set(tokenize(query))
        scored = []
        for i, tf in enumerate(self._tf):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * self._len[i] / self._avgdl)
            for t in terms:
                f = tf.get(t, 0)
                if f:
                    s += self._idf[t] * f * (self.k1 + 1) / (f + norm)
            if s > 0:
                scored.append((s, self.ids[i]))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [(doc_id, score) for score, doc_id in scored[:k]]


def best_snippet(text: str, query: str, width: int = 160) -> str:
    """The line sharing the most query tokens with the query (first wins ties), trimmed."""
    terms = set(tokenize(query))
    best, best_hits = "", -1
    for line in text.splitlines():
        line = line.strip().strip("|").strip()
        if not line or set(line) <= set("|-# "):
            continue
        hits = len(terms & set(tokenize(line)))
        if hits > best_hits:
            best, best_hits = line, hits
    best = " ".join(best.split())
    return best if len(best) <= width else best[: width - 1].rstrip() + "…"
