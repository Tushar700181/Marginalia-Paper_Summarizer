"""Load prompt templates from prompts/*.txt.

Uses string.Template ($name) rather than str.format so JSON braces in prompts
need no escaping.
"""

from __future__ import annotations

from string import Template

from research.config import PROJECT_ROOT

PROMPTS_DIR = PROJECT_ROOT / "prompts"


def load_prompt(name: str, **values: str) -> str:
    path = PROMPTS_DIR / f"{name}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    # substitute() raises KeyError if a placeholder has no value: fail loudly.
    return Template(path.read_text(encoding="utf-8")).substitute(values)
