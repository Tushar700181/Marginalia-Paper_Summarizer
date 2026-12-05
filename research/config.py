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


class ConfigError(Exception):
    """A safe-to-display configuration error."""


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LLMSettings(_Section):
    provider: str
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
    configured_model = environ.get("GEMINI_MODEL") or file_values.get("GEMINI_MODEL")
    gemini_model = str(configured_model).strip() if configured_model else DEFAULT_GEMINI_MODEL
    if not gemini_model:
        gemini_model = DEFAULT_GEMINI_MODEL
    try:
        with config_file.open("rb") as stream:
            raw = tomllib.load(stream)
        llm_raw = dict(raw.get("llm", {}))
        llm_raw["models"] = {"gemini": gemini_model}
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
    if llm.provider != "gemini" or "gemini" not in llm.models:
        raise ConfigError("Only the gemini provider is supported; configure llm.models.gemini")

    value = environ.get("GEMINI_API_KEY") or file_values.get("GEMINI_API_KEY") or ""
    if not value.strip() or value.strip().lower() in {"your-key-here", "changeme", "xxx"}:
        raise ConfigError(f"GEMINI_API_KEY is missing or still a placeholder; set it in {env_file}")
    return Settings(
        llm=llm,
        app=app,
        logging_level=str(raw.get("logging", {}).get("level", "INFO")),
        api_keys={"GEMINI_API_KEY": SecretStr(value.strip())},
    )
