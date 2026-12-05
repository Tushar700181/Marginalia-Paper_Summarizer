"""Split page text into paragraph chunks with exact character offsets (plain Python).

Open decision 4 (settled in Phase 3): chunks are paragraphs. Tavily page text puts one
paragraph per line. Short paragraphs are merged until `min_chars`; paragraphs longer
than `max_chars` are split at the last sentence end before the limit (or at a space).
Every chunk is a slice page[start:end], so a quote found in a chunk maps back to the page.
"""

from __future__ import annotations

import re

from pydantic import BaseModel

_PARAGRAPH = re.compile(r"[^\n]*\S[^\n]*")  # a line with at least one non-space character
_SENTENCE_END = re.compile(r"[.!?][\"')\]]?\s+")


class Chunk(BaseModel):
    index: int
    start: int
    end: int

    def text(self, page: str) -> str:
        return page[self.start : self.end]


def _split_long(page: str, start: int, end: int, max_chars: int) -> list[tuple[int, int]]:
    pieces: list[tuple[int, int]] = []
    while end - start > max_chars:
        window = page[start : start + max_chars]
        cut = None
        for m in _SENTENCE_END.finditer(window):
            if m.end() >= max_chars // 3:  # avoid tiny first pieces
                cut = m.end()
        if cut is None:
            space = window.rfind(" ", max_chars // 3)
            cut = space + 1 if space > 0 else max_chars
        piece_end = start + cut
        pieces.append((start, len(page[:piece_end].rstrip())))
        start = piece_end
        while start < end and page[start].isspace():
            start += 1
    if start < end:
        pieces.append((start, end))
    return pieces


def chunk_page(page: str, min_chars: int, max_chars: int) -> list[Chunk]:
    if min_chars > max_chars:
        raise ValueError("min_chars must not exceed max_chars")
    pieces: list[tuple[int, int]] = []
    for m in _PARAGRAPH.finditer(page):
        s, e = m.start(), m.end()
        while s < e and page[s].isspace():
            s += 1
        while e > s and page[e - 1].isspace():
            e -= 1
        pieces.extend(_split_long(page, s, e, max_chars))

    spans: list[tuple[int, int]] = []
    for s, e in pieces:
        if spans and spans[-1][1] - spans[-1][0] < min_chars and e - spans[-1][0] <= max_chars:
            spans[-1] = (spans[-1][0], e)  # merge a short chunk with the next paragraph
        else:
            spans.append((s, e))
    if len(spans) > 1 and spans[-1][1] - spans[-1][0] < min_chars and spans[-1][1] - spans[-2][0] <= max_chars:
        spans[-2:] = [(spans[-2][0], spans[-1][1])]  # fold a short tail into the previous chunk
    return [Chunk(index=i, start=s, end=e) for i, (s, e) in enumerate(spans)]
