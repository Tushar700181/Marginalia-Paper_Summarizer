"""Load project settings from config.toml and API keys from .env."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE_VAR = "PAPER_SUMMARIZER_ENV_FILE"
CONFIG_FILE_VAR = "PAPER_SUMMARIZER_CONFIG_FILE"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
PROVIDERS = {
    # provider -> (API key variable, model variable, default model)
    "gemini": ("GEMINI_API_KEY", "GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
    "groq": ("GROQ_API_KEY", "GROQ_MODEL", DEFAULT_GROQ_MODEL),
}
PLACEHOLDER_KEYS = {"your-key-here", "changeme", "xxx"}


class ConfigError(Exception):
    """A safe-to-display configuration error."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LLMSettings(_Section):
    provider: str
    fallback: str | None = None
    models: dict[str, str]
    temperature: float = Field(ge=0, le=2)
    request_timeout_seconds: float = Field(gt=0)
    max_validation_retries: int = Field(ge=0, le=5)
    rate_limit_max_retries: int = Field(ge=0, le=20)
    backoff_base_seconds: float = Field(gt=0)
    backoff_max_seconds: float = Field(gt=0)
    min_interval_seconds: float = Field(ge=0, le=60)


class AppSettings(_Section):
    max_pdf_bytes: int = Field(gt=0)
    chunk_min_chars: int = Field(ge=50)
    chunk_max_chars: int = Field(ge=100)
    chunks_per_section: int = Field(ge=1)
    chunks_per_question: int = Field(default=6, ge=1, le=20)
    bm25_k1: float = Field(gt=0, le=5)
    bm25_b: float = Field(ge=0, le=1)
    min_quote_chars: int = Field(ge=5)
    fuzzy_match_threshold: float = Field(ge=0.8, le=1)


class Settings(_Section):
    llm: LLMSettings
    app: AppSettings
    logging_level: str = "INFO"
    api_keys: dict[str, SecretStr]

    def key(self, name: str) -> str:
        return self.api_keys[name].get_secret_value()

    def secret_values(self) -> list[str]:
        return [value.get_secret_value() for value in self.api_keys.values()]

    def provider_chain(self) -> list[str]:
        """Providers to try, in order: the primary, then the fallback (only those with a key)."""
        chain = [self.llm.provider]
        if self.llm.fallback and self.llm.fallback not in chain:
            chain.append(self.llm.fallback)
        return [name for name in chain if PROVIDERS[name][0] in self.api_keys]


def _lookup(name: str, environ: Mapping[str, str], file_values: Mapping[str, str | None]) -> str:
    return str(environ.get(name) or file_values.get(name) or "").strip()


def load_settings(
    env_file: Path | None = None,
    config_file: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    env_file = env_file or Path(os.environ.get(ENV_FILE_VAR, PROJECT_ROOT / ".env"))
    config_file = config_file or Path(os.environ.get(CONFIG_FILE_VAR, PROJECT_ROOT / "config.toml"))
    environ = os.environ if environ is None else environ
    if not config_file.is_file():
        raise ConfigError(f"Config file not found: {config_file}")
    file_values = dotenv_values(env_file) if env_file.is_file() else {}
    models = {
        name: _lookup(model_var, environ, file_values) or default
        for name, (_, model_var, default) in PROVIDERS.items()
    }
    try:
        with config_file.open("rb") as stream:
            raw = tomllib.load(stream)
        llm_raw = dict(raw.get("llm", {}))
        llm_raw["models"] = models
        llm = LLMSettings.model_validate(llm_raw)
        app = AppSettings.model_validate(raw.get("app", {}))
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Config file {config_file} is not valid TOML: {exc}") from None
    except ValidationError as exc:
        details = "\n".join(
            f"  - {'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors(include_url=False, include_input=False)
        )
        raise ConfigError(f"Config file {config_file} has invalid settings:\n{details}") from None

    if set(raw) - {"llm", "app", "logging"}:
        raise ConfigError(f"Config file {config_file} has unknown sections: {sorted(set(raw) - {'llm', 'app', 'logging'})}")
    for name in (llm.provider, llm.fallback):
        if name is not None and name not in PROVIDERS:
            raise ConfigError(f"Unknown LLM provider {name!r}; choose from {sorted(PROVIDERS)}")

    api_keys: dict[str, SecretStr] = {}
    for key_var, _, _ in PROVIDERS.values():
        value = _lookup(key_var, environ, file_values)
        if value and value.lower() not in PLACEHOLDER_KEYS:
            api_keys[key_var] = SecretStr(value)
    wanted = [name for name in (llm.provider, llm.fallback) if name]
    if not any(PROVIDERS[name][0] in api_keys for name in wanted):
        names = " or ".join(PROVIDERS[name][0] for name in wanted)
        raise ConfigError(f"{names} is missing or still a placeholder; set it in {env_file} or the environment")
    return Settings(
        llm=llm,
        app=app,
        logging_level=str(raw.get("logging", {}).get("level", "INFO")),
        api_keys=api_keys,
    )
