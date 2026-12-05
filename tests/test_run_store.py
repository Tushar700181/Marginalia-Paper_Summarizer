from __future__ import annotations

import json
from pathlib import Path

from research.run_store import save_run


def test_run_file_has_timestamp_prompt_and_paper_filename(tmp_path: Path) -> None:
    path = save_run(
        "paper.pdf",
        "compare",
        {"baseline": {"error": None}, "cot": {"error": None}},
        run_dir=tmp_path,
    )

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["timestamp"]
    assert data["prompt_type"] == "compare"
    assert data["paper_filename"] == "paper.pdf"
    assert "baseline" in data["result"]
    assert path.parent == tmp_path
