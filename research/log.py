"""Logging that masks API keys in every formatted line.

Masking happens on the final formatted text (message, args, exception and
stack info), so nothing slips through via %-args or tracebacks.
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import Iterable

MASK = "***"

# Known key formats. Deliberately no generic "long token" rule, so cache hashes
# and URLs stay readable.
KEY_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),  # Google API keys
    re.compile(r"tvly-[0-9A-Za-z_\-]{8,}"),  # Tavily keys (incl. tvly-dev-...)
    re.compile(r"gsk_[0-9A-Za-z]{20,}"),  # Groq keys
    re.compile(r"(?i)(Bearer\s+)[0-9A-Za-z._~+/=\-]+"),  # Authorization headers
]

MIN_SECRET_LENGTH = 8  # shorter configured values are not masked (too many false hits)

_secrets: set[str] = set()


def register_secrets(values: Iterable[str]) -> None:
    """Add exact values (e.g. the configured keys) to mask everywhere."""
    for v in values:
        if v and len(v) >= MIN_SECRET_LENGTH:
            _secrets.add(v)


def mask(text: str) -> str:
    # Longest first so a secret that contains another is fully masked.
    for secret in sorted(_secrets, key=len, reverse=True):
        text = text.replace(secret, MASK)
    for pattern in KEY_PATTERNS:
        if pattern.groups:
            text = pattern.sub(lambda m: m.group(1) + MASK, text)
        else:
            text = pattern.sub(MASK, text)
    return text


class MaskingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return mask(super().format(record))


_HANDLER_NAME = "paper_summarizer_masked"
# google-genai 3.x logs requests via "httpx2", not "httpx".
NOISY_LOGGERS = ("httpx", "httpx2", "httpcore", "urllib3", "google_genai")
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup_logging(level: str = "INFO", secrets: Iterable[str] = ()) -> None:
    """Idempotent: safe to call on every Streamlit rerun."""
    register_secrets(secrets)
    root = logging.getLogger()
    for h in list(root.handlers):
        if h.get_name() == _HANDLER_NAME:
            root.removeHandler(h)
    handler = logging.StreamHandler(sys.stderr)
    handler.set_name(_HANDLER_NAME)
    handler.setFormatter(MaskingFormatter(LOG_FORMAT))
    root.addHandler(handler)
    root.setLevel(level.upper())
    # HTTP client libraries log request lines at INFO; keep them quiet.
    for noisy in NOISY_LOGGERS:
        logging.getLogger(noisy).setLevel(logging.WARNING)
