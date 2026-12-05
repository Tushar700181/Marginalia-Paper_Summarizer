"""Checkpoint 1, part 1: does the quote really exist on the page? (plain Python, no LLM)

Order of checks, first hit wins:
1. exact      - the quote, as given, is a substring of the page text
2. normalised - after decoding HTML entities (open issue #1), Unicode NFKC, mapping
                quote marks/dashes/odd spaces, collapsing whitespace and lowercasing
3. fuzzy      - "tiny differences": a similarity ratio >= threshold against the best
                window of the normalised page, AND the numbers and negation words in the
                quote equal those in the matched page span ("4x" vs "40x" fails), AND the
                quote is not stitched together with an ellipsis
Every match maps back to exact character offsets in the original page, and `page_text`
holds the page's own wording for that span, which is what later steps show and cite.
"""

from __future__ import annotations

import html
import re
import unicodedata
from difflib import SequenceMatcher
from collections.abc import Iterable
from typing import Literal

from pydantic import BaseModel

_ENTITY = re.compile(r"&(?:#[0-9]{1,7}|#[xX][0-9a-fA-F]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});")
_CHAR_MAP = {
    "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"', "«": '"', "»": '"',
    "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'", "`": "'",
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-", "−": "-",
    "×": "x",  # multiplication sign: "4×" reads as "4x"
}
_DROP = {"­", "​", "‌", "‍", "⁠", "﻿"}  # soft hyphen, zero-width chars
_KEEP_DECOMP = ("<super>", "<sub>", "<fraction>")  # never flatten: "10⁶" must not become "106"

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*[a-z%]*")
_NEGATION = re.compile(r"\b(?:not|no|never|none|nor|cannot|without|\w+n't)\b")
_ELLIPSIS = "..."
_STRIP = " \"'.,;:"


def _norm_char(ch: str) -> str:
    if ch in _DROP:
        return ""
    if unicodedata.decomposition(ch).startswith(_KEEP_DECOMP):
        return ch
    out = []
    for c in unicodedata.normalize("NFKC", ch):
        c = _CHAR_MAP.get(c, c)
        out.append(" " if c.isspace() else c.lower())
    return "".join(out)


class NormalisedText:
    """Normalised copy of a text, with a map from each normalised char to its source span."""

    def __init__(self, text: str):
        self.raw = text
        chars: list[str] = []
        starts: list[int] = []
        ends: list[int] = []
        pos = 0
        while pos < len(text):
            line_break_end = _hyphenated_line_break_end(text, pos)
            if line_break_end is not None:
                pos = line_break_end
                continue
            m = _ENTITY.match(text, pos) if text[pos] == "&" else None
            decoded = html.unescape(m.group()) if m else None
            if m and decoded != m.group():
                unit, s, e = decoded, m.start(), m.end()
            else:
                unit, s, e = text[pos], pos, pos + 1
            for ch in unit:
                for c in _norm_char(ch):
                    if c == " " and (not chars or chars[-1] == " "):
                        continue  # collapse runs of whitespace; no leading space
                    chars.append(c)
                    starts.append(s)
                    ends.append(e)
            pos = e
        while chars and chars[-1] == " ":
            chars.pop(), starts.pop(), ends.pop()
        self.text = "".join(chars)
        self._starts, self._ends = starts, ends

    def span(self, i: int, j: int) -> tuple[int, int]:
        """Original-text offsets for normalised slice [i, j)."""
        return self._starts[i], self._ends[j - 1]


def normalise(text: str) -> str:
    return NormalisedText(text).text


def _hyphenated_line_break_end(text: str, pos: int) -> int | None:
    if _CHAR_MAP.get(text[pos], text[pos]) != "-":
        return None
    cursor = pos + 1
    while cursor < len(text) and text[cursor] in " \t":
        cursor += 1
    if cursor < len(text) and text[cursor] == "\r":
        cursor += 1
    if cursor >= len(text) or text[cursor] != "\n":
        return None
    cursor += 1
    while cursor < len(text) and text[cursor] in " \t":
        cursor += 1
    return cursor if cursor < len(text) and text[cursor].isalpha() else None


def _significant(text: str) -> tuple[list[str], list[str]]:
    return sorted(_NUMBER.findall(text)), sorted(_NEGATION.findall(text))


class QuoteMatch(BaseModel):
    found: bool
    method: Literal["exact", "normalised", "fuzzy", "not_found"]
    start: int | None = None  # offsets in the original page text
    end: int | None = None
    page_text: str | None = None  # the page's own wording for the matched span
    score: float | None = None  # similarity ratio for fuzzy matches
    reason: str | None = None  # why it was not found (or noted for fuzzy)


def match_quote(quote: str, page: str | NormalisedText, *, min_chars: int, fuzzy_threshold: float) -> QuoteMatch:
    npage = page if isinstance(page, NormalisedText) else NormalisedText(page)
    raw = npage.raw
    q = quote or ""
    nq = normalise(q).strip(_STRIP)
    if len(nq) < min_chars:
        return QuoteMatch(found=False, method="not_found", reason=f"quote shorter than {min_chars} characters")

    i = raw.find(q)
    if i >= 0:
        return QuoteMatch(found=True, method="exact", start=i, end=i + len(q), page_text=q)

    i = npage.text.find(nq)
    if i >= 0:
        s, e = npage.span(i, i + len(nq))
        return QuoteMatch(found=True, method="normalised", start=s, end=e, page_text=raw[s:e])

    if _ELLIPSIS in nq:
        return QuoteMatch(found=False, method="not_found", reason="quote joins separate parts with an ellipsis")
    return _fuzzy(nq, npage, fuzzy_threshold)


def _fuzzy(nq: str, npage: NormalisedText, threshold: float) -> QuoteMatch:
    text = npage.text
    if not text:
        return QuoteMatch(found=False, method="not_found", reason="page has no text")
    anchor = SequenceMatcher(None, nq, text, autojunk=False).find_longest_match(0, len(nq), 0, len(text))
    if anchor.size == 0:
        return QuoteMatch(found=False, method="not_found", reason="no overlap with page text")
    slack = max(10, len(nq) // 10)
    w0 = max(0, anchor.b - anchor.a - slack)
    w1 = min(len(text), anchor.b - anchor.a + len(nq) + slack)
    window = text[w0:w1]
    blocks = [b for b in SequenceMatcher(None, nq, window, autojunk=False).get_matching_blocks() if b.size]
    if not blocks:
        return QuoteMatch(found=False, method="not_found", reason="no overlap with page text")
    i, j = w0 + blocks[0].b, w0 + blocks[-1].b + blocks[-1].size
    matched = sum(b.size for b in blocks)
    score = round(2 * matched / (len(nq) + (j - i)), 4)  # symmetric: dropped words in the quote also count
    s, e = npage.span(i, j)
    if score < threshold:
        return QuoteMatch(found=False, method="not_found", score=score, start=s, end=e, page_text=npage.raw[s:e],
                          reason=f"best match similarity {score} is below {threshold}")
    q_nums, q_negs = _significant(nq)
    p_nums, p_negs = _significant(text[i:j])
    if q_nums != p_nums:
        return QuoteMatch(found=False, method="not_found", score=score, start=s, end=e, page_text=npage.raw[s:e],
                          reason=f"numbers differ: quote {q_nums} vs page {p_nums}")
    if q_negs != p_negs:
        return QuoteMatch(found=False, method="not_found", score=score, start=s, end=e, page_text=npage.raw[s:e],
                          reason=f"negations differ: quote {q_negs} vs page {p_negs}")
    return QuoteMatch(found=True, method="fuzzy", start=s, end=e, page_text=npage.raw[s:e], score=score)


class Context(BaseModel):
    start: int
    end: int
    text: str
    truncated: bool


def context_around(page: str, start: int, end: int, max_chars: int) -> Context:
    """The paragraph(s) around page[start:end], widened by whole neighbouring paragraphs up to max_chars.

    If the paragraph holding the quote is itself longer than max_chars, a window centred on
    the quote is cut at word boundaries instead (truncated=True).
    """
    s = page.rfind("\n", 0, start) + 1
    e = page.find("\n", end)
    e = len(page) if e < 0 else e
    if e - s > max_chars:
        room = max(0, max_chars - (end - start))
        s2 = max(s, start - room // 2)
        e2 = min(e, end + (room - (start - s2)))
        if s2 > s:
            sp = page.find(" ", s2, start)
            s2 = sp + 1 if sp >= 0 else s2
        if e2 < e:
            sp = page.rfind(" ", end, e2)
            e2 = sp if sp >= 0 else e2
        return Context(start=s2, end=e2, text=page[s2:e2], truncated=True)
    grew = True
    while grew:
        grew = False
        if s > 0:
            ps = page.rfind("\n", 0, s - 1) + 1  # start of the previous line (blank lines are absorbed)
            if e - ps <= max_chars:
                s, grew = ps, True
        if e < len(page):
            ne = page.find("\n", e + 1)
            ne = len(page) if ne < 0 else ne
            if ne - s <= max_chars:
                e, grew = ne, True
    while s < start and page[s].isspace():
        s += 1
    while e > end and page[e - 1].isspace():
        e -= 1
    return Context(start=s, end=e, text=page[s:e], truncated=False)


_DIGITS = re.compile(r"\d+(?:[.,]\d+)*")
_WORD = re.compile(r"[a-z]+")


def narrowing_problem(narrowed: str, original: str, quote: str, evaluative_words: Iterable[str] = ()) -> str | None:
    """Python guard for a narrowed claim (checkpoint 1, partial items). Returns why it fails, or None.

    - it must differ from the original claim (otherwise nothing was narrowed)
    - every number in it must appear in the quote: it may drop numbers, never add or change one
      (numeric values are compared, since a claim is a paraphrase, not a copy)
    - it must contain a negation exactly when the quote does (catches a dropped or added "not");
      conservative: a narrowing that leaves out a negated clause of the quote is also rejected
    - it must not use an evaluative word from `evaluative_words` (config) that the quote does not use
      ("low", "fast", "best", "always", ...): a narrowed claim may not add a judgement
    """
    nn, nq = normalise(narrowed).strip(_STRIP), normalise(quote)
    if not nn:
        return "narrowed claim is empty"
    if nn == normalise(original).strip(_STRIP):
        return "narrowed claim is the same as the original claim"
    extra = sorted(set(_DIGITS.findall(nn)) - set(_DIGITS.findall(nq)))
    if extra:
        return f"narrowed claim has numbers not in the quote: {extra}"
    n_neg, q_neg = _NEGATION.findall(nn), _NEGATION.findall(nq)
    if bool(n_neg) != bool(q_neg):
        return f"negation differs: narrowed claim {n_neg or 'none'} vs quote {q_neg or 'none'}"
    words = {w.lower() for w in evaluative_words}
    if words:
        added = sorted((set(_WORD.findall(nn)) & words) - set(_WORD.findall(nq)))
        if added:
            return f"narrowed claim adds evaluative words not in the quote: {added}"
    return None
