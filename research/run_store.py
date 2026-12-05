"""Persist run metadata and summary outputs under runs/."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel

from research.config import PROJECT_ROOT


def _file_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-.")
    return cleaned[:80] or "paper"


def save_run(
    paper_filename: str,
    prompt_type: str,
    result: dict | BaseModel,
    *,
    run_dir: Path | None = None,
) -> Path:
    saved_at = datetime.now(timezone.utc)
    timestamp = saved_at.strftime("%Y%m%dT%H%M%S.%fZ")
    filename = Path(paper_filename).name
    result_data = result.model_dump(mode="json") if isinstance(result, BaseModel) else result
    output = {
        "timestamp": saved_at.isoformat(),
        "prompt_type": prompt_type,
        "paper_filename": filename,
        "result": result_data,
    }
    directory = run_dir or PROJECT_ROOT / "runs"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{timestamp}_{_file_component(prompt_type)}_{_file_component(Path(filename).stem)}.json"
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
