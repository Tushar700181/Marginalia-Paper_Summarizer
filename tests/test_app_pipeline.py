from __future__ import annotations

from pathlib import Path

import app as app_module
from research.config import PROJECT_ROOT, load_settings
from research.models import (
    CotSummaryResponse,
    Finding,
    LimitationsSection,
    SummaryResponse,
    SummarySection,
)
from research.pdf import PdfPage


class FakeStatus:
    def __init__(self) -> None:
        self.messages: list[str] = []
        self.updates: list[dict] = []

    def __enter__(self) -> "FakeStatus":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        return None

    def write(self, message: str) -> None:
        self.messages.append(message)

    def update(self, **kwargs) -> None:
        self.updates.append(kwargs)


def test_pipeline_progress_runs_single_and_compare_with_fake_llm(
    tmp_path: Path,
    monkeypatch,
) -> None:
    env_file = tmp_path / "test.env"
    env_file.write_text("GEMINI_API_KEY=fake-test-key\n", encoding="utf-8")
    settings = load_settings(
        env_file=env_file,
        config_file=PROJECT_ROOT / "config.toml",
        environ={},
    )
    page_text = (
        "The research problem is to improve document evidence. The method uses a model "
        "and dataset in an experiment. Results show measurable findings and outcomes. "
        "The authors describe limitations and future work for further evaluation. "
    ) * 5
    pages = [PdfPage(number=1, text=page_text)]
    quote = "The research problem is to improve document evidence."
    section = SummarySection(
        summary="The paper studies document evidence.",
        findings=[Finding(claim="It studies document evidence.", chunk_id="p1-c0", quote=quote)],
    )
    limitations = LimitationsSection(
        summary="The paper does not state limitations explicitly",
        findings=[],
        future_work=[],
    )
    baseline = SummaryResponse(
        problem=section,
        method=SummarySection(summary="Not stated.", findings=[]),
        key_findings=SummarySection(summary="Not stated.", findings=[]),
        limitations=limitations,
        document_type="research_paper",
        risk_domain="none",
        refinement_supported=True,
    )
    cot = CotSummaryResponse(
        problem=section,
        method=baseline.method,
        key_findings=baseline.key_findings,
        limitations=limitations,
        reasoning_notes=[],
        document_type="research_paper",
        risk_domain="none",
        refinement_supported=True,
    )
    schemas: list[type] = []

    def fake_llm(prompt: str, output_schema: type, *, purpose: str):
        schemas.append(output_schema)
        return baseline if output_schema is SummaryResponse else cot

    statuses: list[FakeStatus] = []

    def make_status(*args, **kwargs) -> FakeStatus:
        status = FakeStatus()
        statuses.append(status)
        return status

    monkeypatch.setattr(app_module, "load_settings", lambda: settings)
    monkeypatch.setattr(app_module, "extract_pdf_pages", lambda *args, **kwargs: pages)
    monkeypatch.setattr(app_module, "setup_logging", lambda *args, **kwargs: None)
    monkeypatch.setattr(app_module.st, "status", make_status)

    single_summary, single_comparison, single_prepared, _ = app_module._run_pipeline(
        "summarize",
        "baseline",
        "",
        "paper.pdf",
        "paper.pdf",
        b"fake pdf bytes",
        llm=fake_llm,
    )
    compare_summary, comparison, compare_prepared, _ = app_module._run_pipeline(
        "summarize",
        "compare",
        "",
        "paper.pdf",
        "paper.pdf",
        b"fake pdf bytes",
        llm=fake_llm,
    )

    assert single_summary is not None
    assert single_comparison is None
    assert compare_summary is None
    assert comparison is not None
    assert single_prepared is not None and compare_prepared is not None
    assert schemas == [SummaryResponse, SummaryResponse, CotSummaryResponse]
    assert single_prepared.total_chunks > 0
    assert sum(map(len, single_prepared.retrieved_by_section.values())) > 0
    assert "Extracted text from 1 pages." in statuses[0].messages
    assert any("Split into" in message and "chunks" in message for message in statuses[0].messages)
    assert any("Calling Gemini (gemini-3.5-flash-lite)." in message for message in statuses[0].messages)
    assert statuses[0].updates[-1]["label"] == "Verified 1/1 quotes: 1 verified, 0 flagged"
    assert any("Calling Gemini (gemini-3.5-flash-lite) — Baseline." in message for message in statuses[1].messages)
    assert any(
        "Calling Gemini (gemini-3.5-flash-lite) — Chain of Thought." in message
        for message in statuses[1].messages
    )
    assert statuses[1].updates[-1]["label"] == "Verified 2/2 quotes: 2 verified, 0 flagged"
