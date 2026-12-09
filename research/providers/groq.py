"""Groq adapter (OpenAI-compatible chat completions), stdlib HTTP only.

Used as the free fallback when Gemini is rate-limited. Groq's structured-output
mode is requested in best-effort form (`strict: false`) because the Pydantic
schemas have optional fields; call_llm still validates every reply.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from research.llm import LLMProviderError, LLMResponse, ProviderUnavailableError, RateLimitError
from research.log import MASK, mask

API_URL = "https://api.groq.com/openai/v1/chat/completions"
MAX_ERROR_MESSAGE_CHARS = 300

Transport = Callable[[urllib.request.Request, float], tuple[int, dict[str, str], bytes]]


def _urllib_transport(request: urllib.request.Request, timeout: float) -> tuple[int, dict[str, str], bytes]:
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers or {}), exc.read()
    except (urllib.error.URLError, TimeoutError) as exc:
        raise ProviderUnavailableError(f"Groq request failed: {type(exc).__name__}") from None


class GroqProvider:
    name = "groq"

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float,
        timeout_seconds: float,
        transport: Transport | None = None,
    ):
        self.model = model
        self._api_key = api_key
        self._temperature = temperature
        self._timeout = timeout_seconds
        self._transport = transport or _urllib_transport

    def _safe(self, text: str) -> str:
        text = text.replace(self._api_key, MASK) if self._api_key else text
        text = mask(" ".join(text.split()))
        return text[:MAX_ERROR_MESSAGE_CHARS] + ("…" if len(text) > MAX_ERROR_MESSAGE_CHARS else "")

    def generate(self, prompt: str, json_schema: dict) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "temperature": self._temperature,
            "messages": [
                {"role": "system", "content": "Reply with one JSON object that matches the supplied schema."},
                {"role": "user", "content": prompt},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "response", "strict": False, "schema": json_schema},
            },
        }
        request = urllib.request.Request(
            API_URL,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "User-Agent": "paper-summarizer",
            },
            method="POST",
        )
        status, headers, raw = self._transport(request, self._timeout)
        if status != 200:
            try:
                detail = json.loads(raw).get("error", {}).get("message", "")
            except (ValueError, AttributeError):
                detail = raw[:200].decode("utf-8", "replace")
            msg = f"Groq API error {status}: {self._safe(str(detail))}"
            if status == 429:
                retry_after = headers.get("retry-after") or headers.get("Retry-After")
                try:
                    wait = float(retry_after) if retry_after else None
                except ValueError:
                    wait = None
                raise RateLimitError(msg, retry_after=wait)
            if status in {500, 502, 503, 504}:
                raise ProviderUnavailableError(msg)
            raise LLMProviderError(msg)

        data = json.loads(raw)
        text = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        usage = data.get("usage") or {}
        return LLMResponse(text=text, tokens_in=usage.get("prompt_tokens"), tokens_out=usage.get("completion_tokens"))
