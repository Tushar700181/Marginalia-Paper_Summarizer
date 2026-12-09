"""Fetch a paper's PDF from arXiv by ID or link.

Only arxiv.org is ever contacted, and the ID is validated first, so a user cannot
make the app fetch an arbitrary URL.
"""

from __future__ import annotations

import re
import urllib.error
import urllib.request
from collections.abc import Callable

from research.pdf import PdfInputError

# New-style IDs (2101.00001, optional version) and old-style (hep-th/9901001).
_NEW_ID = r"\d{4}\.\d{4,5}(?:v\d+)?"
_OLD_ID = r"[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?"
_ID = re.compile(rf"^(?:{_NEW_ID}|{_OLD_ID})$")
_URL = re.compile(
    rf"^(?:https?://)?(?:www\.|export\.)?arxiv\.org/(?:abs|pdf)/(?P<id>{_NEW_ID}|{_OLD_ID})(?:\.pdf)?/?(?:[?#].*)?$"
)

Fetcher = Callable[[str, int, float], bytes]


def parse_arxiv_id(text: str) -> str:
    """Return the arXiv ID in `text` (a bare ID, `arXiv:ID`, or an abs/pdf link)."""
    value = text.strip()
    if value.lower().startswith("arxiv:"):
        value = value[6:].strip()
    if _ID.match(value):
        return value
    match = _URL.match(value)
    if match:
        return match.group("id")
    raise PdfInputError("Enter an arXiv ID like 1706.03762 or a link like https://arxiv.org/abs/1706.03762.")


def _http_fetch(url: str, max_bytes: int, timeout: float) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "paper-summarizer (educational demo)"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            data = resp.read(max_bytes + 1)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise PdfInputError("arXiv has no paper with that ID.") from None
        raise PdfInputError(f"arXiv returned HTTP {exc.code}. Try again in a minute.") from None
    except (urllib.error.URLError, TimeoutError):
        raise PdfInputError("Could not reach arXiv. Check the connection or upload the PDF instead.") from None
    if len(data) > max_bytes:
        raise PdfInputError(f"The arXiv PDF exceeds the {max_bytes:,}-byte limit.")
    return data


def fetch_arxiv_pdf(
    text: str,
    *,
    max_bytes: int,
    timeout: float = 30,
    fetch: Fetcher = _http_fetch,
) -> tuple[str, bytes]:
    """Return (file name, PDF bytes) for the arXiv paper named in `text`."""
    arxiv_id = parse_arxiv_id(text)
    content = fetch(f"https://arxiv.org/pdf/{arxiv_id}", max_bytes, timeout)
    return f"arXiv-{arxiv_id.replace('/', '_')}.pdf", content
