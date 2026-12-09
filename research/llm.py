"""The single entry point for LLM calls: call_llm(prompt, output_schema).

Providers sit behind the small `LLMProvider` protocol, so switching provider is
a config change. call_llm owns retries, validation and logging; providers only
send one request and translate their errors.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from research.config import LLMSettings, Settings, load_settings
from research.prompts import load_prompt

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class LLMResponse:
    text: str
    tokens_in: int | None
    tokens_out: int | None  # includes any "thinking" tokens, since they are billed as output


class LLMProvider(Protocol):
    name: str
    model: str

    def generate(self, prompt: str, json_schema: dict) -> LLMResponse: ...


class LLMError(Exception):
    """Base class. Messages never contain keys."""


class RetryableError(LLMError):
    """Temporary provider failure. call_llm retries it with backoff."""

    status = "retryable"  # label used in logs

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class RateLimitError(RetryableError):
    """429: provider said slow down."""

    status = "rate_limited"


class ProviderUnavailableError(RetryableError):
    """503/504: provider overloaded or timed out."""

    status = "unavailable"


class LLMProviderError(LLMError):
    """Non-retryable provider failure (bad request, auth, etc.)."""


class LLMOutputError(LLMError):
    """The reply never matched the schema within the retry budget."""


class FallbackProvider:
    """Tries providers in order. A temporary failure (rate limit, outage) moves on
    to the next provider; the last provider's error is raised if all fail."""

    def __init__(self, providers: list[LLMProvider]):
        if not providers:
            raise LLMProviderError("No LLM provider has an API key configured")
        self.providers = providers
        self.last_used: LLMProvider = providers[0]

    @property
    def name(self) -> str:
        return "+".join(p.name for p in self.providers)

    @property
    def model(self) -> str:
        return self.last_used.model

    def generate(self, prompt: str, json_schema: dict) -> LLMResponse:
        for index, provider in enumerate(self.providers):
            try:
                resp = provider.generate(prompt, json_schema)
            except RetryableError as exc:
                if index == len(self.providers) - 1:
                    raise
                logger.warning("llm_fallback from=%s to=%s reason=%s",
                               provider.name, self.providers[index + 1].name, exc.status)
                continue
            self.last_used = provider
            return resp
        raise AssertionError("unreachable")


def make_provider(settings: Settings, provider: str | None = None, model: str | None = None) -> LLMProvider:
    """Build one provider from config. `provider`/`model` override config."""
    name = provider or settings.llm.provider
    model = model or settings.llm.models.get(name)
    if not model:
        raise LLMProviderError(f"No model configured for provider {name!r}")
    common = {"model": model, "temperature": settings.llm.temperature,
              "timeout_seconds": settings.llm.request_timeout_seconds}
    if name == "gemini":
        from research.providers.gemini import GeminiProvider

        return GeminiProvider(api_key=settings.key("GEMINI_API_KEY"), **common)
    if name == "groq":
        from research.providers.groq import GroqProvider

        return GroqProvider(api_key=settings.key("GROQ_API_KEY"), **common)
    raise LLMProviderError(f"Unknown provider: {name}")


def make_default_provider(settings: Settings) -> LLMProvider:
    """The configured primary provider, falling back to the secondary one when it has a key."""
    chain = [make_provider(settings, name) for name in settings.provider_chain()]
    return chain[0] if len(chain) == 1 else FallbackProvider(chain)


_default: tuple[LLMProvider, LLMSettings] | None = None


def _get_default() -> tuple[LLMProvider, LLMSettings]:
    global _default
    if _default is None:
        settings = load_settings()
        _default = (make_default_provider(settings), settings.llm)
    return _default


def _summarise_errors(exc: ValidationError, limit: int = 10) -> str:
    lines = []
    for err in exc.errors(include_url=False, include_input=False)[:limit]:
        loc = ".".join(str(p) for p in err["loc"]) or "(root)"
        lines.append(f"- {loc}: {err['msg']}")
    return "\n".join(lines)


@dataclass
class CallRecord:
    """One call_llm invocation, for run files and the provider test. No prompt text."""

    purpose: str
    provider: str
    model: str
    status: str = "pending"  # ok | invalid_output | rate_limited | unavailable | provider_error
    attempts: int = 0  # validation attempts actually sent (1 = first try)
    first_try_valid: bool = False
    retry_waits: int = 0  # rate-limit / unavailable backoffs
    tokens_in: int = 0
    tokens_out: int = 0
    ms: int = 0
    pacing_ms: int = 0  # time spent waiting for the client-side minimum interval
    error: str | None = None


class _Pacer:
    """Client-side minimum interval between requests to the same provider.

    Free tiers limit requests per minute; spacing requests avoids 429s instead of
    recovering from them with long backoffs. Retries are paced too.
    """

    def __init__(self) -> None:
        self.last: dict[str, float] = {}

    def wait(self, key: str, interval: float, sleep: Callable[[float], None], clock: Callable[[], float]) -> float:
        waited = 0.0
        if interval > 0 and key in self.last:
            gap = clock() - self.last[key]
            if gap < interval:
                waited = interval - gap
                sleep(waited)
        self.last[key] = clock()
        return waited


_pacer = _Pacer()


def _generate_with_backoff(
    provider: LLMProvider,
    prompt: str,
    json_schema: dict,
    cfg: LLMSettings,
    purpose: str,
    attempt: int,
    sleep: Callable[[float], None],
    rec: CallRecord,
    clock: Callable[[], float] = time.monotonic,
) -> LLMResponse:
    for rl_try in range(cfg.rate_limit_max_retries + 1):
        rec.pacing_ms += int(1000 * _pacer.wait(provider.name, cfg.min_interval_seconds, sleep, clock))
        start = time.perf_counter()
        try:
            resp = provider.generate(prompt, json_schema)
        except RetryableError as exc:
            ms = int((time.perf_counter() - start) * 1000)
            if rl_try >= cfg.rate_limit_max_retries:
                logger.warning(
                    "llm_call purpose=%s model=%s attempt=%d status=%s ms=%d giving_up_after=%d",
                    purpose, provider.model, attempt, exc.status, ms, rl_try,
                )
                raise
            delay = min(cfg.backoff_base_seconds * 2**rl_try, cfg.backoff_max_seconds)
            if exc.retry_after is not None:
                delay = min(max(delay, exc.retry_after), cfg.backoff_max_seconds)
            logger.warning(
                "llm_call purpose=%s model=%s attempt=%d status=%s ms=%d wait_s=%.1f",
                purpose, provider.model, attempt, exc.status, ms, delay,
            )
            rec.retry_waits += 1
            sleep(delay)
            continue
        ms = int((time.perf_counter() - start) * 1000)
        logger.info(
            "llm_call purpose=%s provider=%s model=%s attempt=%d tokens_in=%s tokens_out=%s ms=%d",
            purpose, provider.name, provider.model, attempt, resp.tokens_in, resp.tokens_out, ms,
        )
        rec.tokens_in += resp.tokens_in or 0
        rec.tokens_out += resp.tokens_out or 0
        return resp
    raise AssertionError("unreachable")


def call_llm(
    prompt: str,
    output_schema: type[T],
    *,
    purpose: str = "unspecified",
    call_log: list[CallRecord] | None = None,
    provider: LLMProvider | None = None,
    llm_settings: LLMSettings | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> T:
    """Send `prompt`, return a validated `output_schema` instance.

    On invalid JSON / schema mismatch, re-prompts up to
    `max_validation_retries` times with the validation errors included.
    If `call_log` is given, one CallRecord is appended (success or failure).
    `provider`, `llm_settings`, `sleep` and `clock` exist for tests; normal callers omit them.
    Requests to one provider are spaced at least `min_interval_seconds` apart (config).
    """
    if provider is None or llm_settings is None:
        default_provider, default_cfg = _get_default()
        provider = provider or default_provider
        llm_settings = llm_settings or default_cfg

    rec = CallRecord(purpose=purpose, provider=provider.name, model=provider.model)
    start = time.perf_counter()
    try:
        result = _call(prompt, output_schema, purpose, provider, llm_settings, sleep, rec, clock)
        rec.status = "ok"
        rec.model = provider.model  # a fallback chain reports the model that actually answered
        return result
    except LLMOutputError as exc:
        rec.status, rec.error = "invalid_output", str(exc)
        raise
    except RetryableError as exc:
        rec.status, rec.error = exc.status, str(exc)
        raise
    except LLMError as exc:
        rec.status, rec.error = "provider_error", str(exc)
        raise
    finally:
        rec.ms = int((time.perf_counter() - start) * 1000)
        if call_log is not None:
            call_log.append(rec)


def _call(
    prompt: str,
    output_schema: type[T],
    purpose: str,
    provider: LLMProvider,
    llm_settings: LLMSettings,
    sleep: Callable[[float], None],
    rec: CallRecord,
    clock: Callable[[], float] = time.monotonic,
) -> T:
    json_schema = output_schema.model_json_schema()
    attempts = llm_settings.max_validation_retries + 1
    current_prompt = prompt
    last_error: ValidationError | None = None

    for attempt in range(1, attempts + 1):
        rec.attempts = attempt
        resp = _generate_with_backoff(provider, current_prompt, json_schema, llm_settings, purpose, attempt, sleep, rec,
                                      clock)
        try:
            result = output_schema.model_validate_json(resp.text)
            rec.first_try_valid = attempt == 1
            return result
        except ValidationError as exc:
            last_error = exc
            summary = _summarise_errors(exc)
            logger.warning(
                "llm_call purpose=%s attempt=%d/%d status=invalid_output errors=%d",
                purpose, attempt, attempts, exc.error_count(),
            )
            current_prompt = load_prompt("json_retry", original_prompt=prompt, errors=summary)

    assert last_error is not None
    raise LLMOutputError(
        f"{output_schema.__name__} not returned after {attempts} attempts (purpose={purpose}):\n"
        + _summarise_errors(last_error)
    )
