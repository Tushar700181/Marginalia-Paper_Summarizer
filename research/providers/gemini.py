"""Gemini adapter. The only module that imports the Gemini SDK."""

from __future__ import annotations

from typing import Any

from google import genai
from google.genai import errors, types

from research.llm import LLMProviderError, LLMResponse, ProviderUnavailableError, RateLimitError
from research.log import MASK, mask

RATE_LIMIT_CODES = {429}
UNAVAILABLE_CODES = {503, 504}  # overloaded / deadline exceeded: temporary
MAX_ERROR_MESSAGE_CHARS = 300


class GeminiProvider:
    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float,
        timeout_seconds: float,
        client: Any | None = None,
    ):
        self.model = model
        self._temperature = temperature
        self._api_key = api_key  # kept only to scrub it from error text
        self._client = client or genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
        )

    def _safe_message(self, exc: errors.APIError) -> str:
        text = str(getattr(exc, "message", "") or "")
        if self._api_key:
            text = text.replace(self._api_key, MASK)
        text = mask(" ".join(text.split()))
        if len(text) > MAX_ERROR_MESSAGE_CHARS:
            text = text[:MAX_ERROR_MESSAGE_CHARS] + "…"
        return text

    def generate(self, prompt: str, json_schema: dict) -> LLMResponse:
        config = types.GenerateContentConfig(
            temperature=self._temperature,
            response_mime_type="application/json",
            response_json_schema=json_schema,
        )
        try:
            resp = self._client.models.generate_content(model=self.model, contents=prompt, config=config)
        except errors.APIError as exc:
            # Google's message is useful for diagnosis; it is masked before use.
            msg = f"Gemini API error {exc.code} ({exc.status}): {self._safe_message(exc)}"
            if exc.code in RATE_LIMIT_CODES:
                raise RateLimitError(msg) from None
            if exc.code in UNAVAILABLE_CODES:
                raise ProviderUnavailableError(msg) from None
            raise LLMProviderError(msg) from None

        usage = resp.usage_metadata
        tokens_in = getattr(usage, "prompt_token_count", None) if usage else None
        out = getattr(usage, "candidates_token_count", None) if usage else None
        thoughts = getattr(usage, "thoughts_token_count", None) if usage else None
        tokens_out = None if out is None and thoughts is None else (out or 0) + (thoughts or 0)
        # resp.text is None when the reply was blocked or empty; "" then fails validation and is retried.
        return LLMResponse(text=resp.text or "", tokens_in=tokens_in, tokens_out=tokens_out)
