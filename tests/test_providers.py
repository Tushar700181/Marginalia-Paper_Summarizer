"""Groq adapter, provider fallback and multi-provider config. No network calls."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from research.config import PROJECT_ROOT, ConfigError, load_settings
from research.llm import (
    FallbackProvider,
    LLMProviderError,
    LLMResponse,
    RateLimitError,
    make_default_provider,
)
from research.providers.groq import GroqProvider


def _groq(status: int, body: dict, headers: dict | None = None) -> tuple[GroqProvider, list]:
    sent: list = []

    def transport(request, timeout):
        sent.append(request)
        return status, headers or {}, json.dumps(body).encode()

    return GroqProvider("gsk_" + "a" * 30, "openai/gpt-oss-20b", 0.1, 5, transport=transport), sent


def test_groq_success_requests_json_schema_and_reads_usage() -> None:
    provider, sent = _groq(200, {
        "choices": [{"message": {"content": '{"ok": true}'}}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3},
    })
    resp = provider.generate("hello", {"type": "object"})
    body = json.loads(sent[0].data)
    assert resp == LLMResponse(text='{"ok": true}', tokens_in=12, tokens_out=3)
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["schema"] == {"type": "object"}
    assert body["model"] == "openai/gpt-oss-20b"


def test_groq_errors_map_to_retryable_and_hide_key() -> None:
    key = "gsk_" + "a" * 30
    provider, _ = _groq(429, {"error": {"message": f"slow down {key}"}}, {"retry-after": "7"})
    with pytest.raises(RateLimitError) as info:
        provider.generate("x", {})
    assert info.value.retry_after == 7
    assert key not in str(info.value)

    provider, _ = _groq(401, {"error": {"message": "bad key"}})
    with pytest.raises(LLMProviderError):
        provider.generate("x", {})


class _Fake:
    def __init__(self, name: str, error: Exception | None = None):
        self.name, self.model, self.error, self.calls = name, f"{name}-model", error, 0

    def generate(self, prompt, schema):
        self.calls += 1
        if self.error:
            raise self.error
        return LLMResponse(text="{}", tokens_in=1, tokens_out=1)


def test_fallback_moves_on_after_rate_limit_only() -> None:
    primary, backup = _Fake("gemini", RateLimitError("429")), _Fake("groq")
    chain = FallbackProvider([primary, backup])
    assert chain.generate("p", {}).text == "{}"
    assert (primary.calls, backup.calls) == (1, 1)
    assert chain.model == "groq-model"

    bad = FallbackProvider([_Fake("gemini", LLMProviderError("400")), _Fake("groq")])
    with pytest.raises(LLMProviderError):
        bad.generate("p", {})


def test_config_uses_fallback_only_when_its_key_exists(tmp_path: Path) -> None:
    config = PROJECT_ROOT / "config.toml"
    missing = tmp_path / "none.env"
    only_gemini = load_settings(env_file=missing, config_file=config, environ={"GEMINI_API_KEY": "g-key-12345"})
    both = load_settings(
        env_file=missing, config_file=config,
        environ={"GEMINI_API_KEY": "g-key-12345", "GROQ_API_KEY": "gsk_key_12345"},
    )
    only_groq = load_settings(env_file=missing, config_file=config, environ={"GROQ_API_KEY": "gsk_key_12345"})

    assert only_gemini.provider_chain() == ["gemini"]
    assert both.provider_chain() == ["gemini", "groq"]
    assert only_groq.provider_chain() == ["groq"]
    assert isinstance(make_default_provider(both), FallbackProvider)
    assert isinstance(make_default_provider(only_groq), GroqProvider)

    with pytest.raises(ConfigError, match="GEMINI_API_KEY or GROQ_API_KEY"):
        load_settings(env_file=missing, config_file=config, environ={"GEMINI_API_KEY": "your-key-here"})
