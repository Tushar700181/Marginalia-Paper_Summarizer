"""Okapi BM25 in plain Python, for ranking a page's chunks against its sub-questions.

score(D, Q) = sum over query terms q of  IDF(q) * tf(q,D) * (k1 + 1) / (tf(q,D) + k1 * (1 - b + b * |D| / avgdl))
IDF(q) = ln(1 + (N - df(q) + 0.5) / (df(q) + 0.5))   (non-negative variant)
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from pydantic import BaseModel

from research.evidence.chunking import Chunk

# Words, and numbers that keep their decimal point or suffix ("3.25", "4x", "1.5.6").
_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*[a-z]*")
STOPWORDS = frozenset(
    "a an and are as at be but by can do does for from has have how in is it its of on or "
    "that the their them they this to was what when where which while who why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, docs: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        self.n = len(docs)
        self.avgdl = (sum(self.lens) / self.n) if self.n else 0.0
        df: Counter[str] = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        self.idf = {t: math.log(1 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query: Sequence[str]) -> list[float]:
        out = []
        for tf, dl in zip(self.tfs, self.lens, strict=True):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * (dl / self.avgdl if self.avgdl else 0))
            for q in query:
                f = tf.get(q, 0)
                if f:
                    s += self.idf[q] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out


class RankedChunk(BaseModel):
    chunk: Chunk
    score: float


def rank_chunks(page: str, chunks: list[Chunk], queries: list[str], top_k: int,
                k1: float = 1.5, b: float = 0.75) -> list[RankedChunk]:
    """Top `top_k` chunks by summed BM25 score over `queries`, returned in page order.

    Chunks scoring 0 for every query are never returned.
    """
    bm = BM25([tokenize(c.text(page)) for c in chunks], k1=k1, b=b)
    totals = [0.0] * len(chunks)
    for q in queries:
        for i, s in enumerate(bm.score(tokenize(q))):
            totals[i] += s
    best = sorted((i for i in range(len(chunks)) if totals[i] > 0), key=lambda i: (-totals[i], i))[:top_k]
    return [RankedChunk(chunk=chunks[i], score=round(totals[i], 6)) for i in sorted(best)]
