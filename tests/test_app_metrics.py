from __future__ import annotations

import app as app_module
from research.models import CheckedFinding, CheckedSection, CheckedSummary, Finding
from research.summarizer import PromptRun


def _summary_with_findings() -> CheckedSummary:
    finding = CheckedFinding(
        finding=Finding(
            claim="The result improved by 3–5%.",
            chunk_id="p1-c0",
            quote="The result improved by 3-5%.",
        ),
        page_number=1,
        verification_status="exact",
        verification_note="Found.",
    )
    section = CheckedSection(summary="Summary.", findings=[finding])
    empty_section = CheckedSection(summary="Not stated.", findings=[])
    return CheckedSummary(
        document_name="paper.pdf",
        problem=section,
        method=empty_section,
        key_findings=empty_section,
        limitations=empty_section,
    )


def test_distinct_number_metric_normalizes_and_deduplicates_ranges() -> None:
    summary = _summary_with_findings()

    assert app_module._summary_numbers(summary) == ["3-5%"]
    metrics = app_module._prompt_metrics(PromptRun(summary=summary, elapsed_seconds=1.0))
    assert metrics["Distinct numbers cited"] == "3-5%"
    assert "Numbers in findings" not in metrics
