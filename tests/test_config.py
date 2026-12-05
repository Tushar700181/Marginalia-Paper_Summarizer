from __future__ import annotations

from pathlib import Path

from research.config import DEFAULT_GEMINI_MODEL, PROJECT_ROOT, load_settings


def test_gemini_model_defaults_when_not_configured(tmp_path: Path) -> None:
    settings = load_settings(
        env_file=tmp_path / "missing.env",
        config_file=PROJECT_ROOT / "config.toml",
        environ={"GEMINI_API_KEY": "test-key"},
    )

    assert settings.llm.models["gemini"] == DEFAULT_GEMINI_MODEL


def test_gemini_model_uses_environment_then_dotenv(tmp_path: Path) -> None:
    env_file = tmp_path / "test.env"
    env_file.write_text("GEMINI_API_KEY=test-key\nGEMINI_MODEL=file-model\n", encoding="utf-8")
    config_file = PROJECT_ROOT / "config.toml"

    from_file = load_settings(env_file=env_file, config_file=config_file, environ={})
    from_environment = load_settings(
        env_file=env_file,
        config_file=config_file,
        environ={"GEMINI_API_KEY": "test-key", "GEMINI_MODEL": "environment-model"},
    )

    assert from_file.llm.models["gemini"] == "file-model"
    assert from_environment.llm.models["gemini"] == "environment-model"
