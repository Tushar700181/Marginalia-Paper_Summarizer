from __future__ import annotations

from io import BytesIO

import pytest
from pydantic import SecretStr
from pypdf import PdfWriter

import app as app_module
from research.config import AppSettings, LLMSettings, Settings
from research.evidence.chunking import chunk_page
from research.llm import RateLimitError
from research.models import (
    CheckedSection,
    CheckedSummary,
    CotSummaryResponse,
    Finding,
    LimitationsSection,
    SummaryResponse,
    SummarySection,
)
from research.pdf import PdfInputError, PdfPage, extract_pdf_pages
from research import summarizer as summarizer_module
from research.summarizer import compare_pages, summarize_pages


def _settings(*, chunk_max_chars: int = 1000) -> Settings:
    return Settings(
        llm=LLMSettings(
            provider="gemini",
            models={"gemini": "fake"},
            temperature=0,
            request_timeout_seconds=10,
            max_validation_retries=0,
            rate_limit_max_retries=0,
            backoff_base_seconds=1,
            backoff_max_seconds=2,
            min_interval_seconds=0,
        ),
        app=AppSettings(
            max_pdf_bytes=10000,
            chunk_min_chars=50,
            chunk_max_chars=chunk_max_chars,
            chunks_per_section=2,
            bm25_k1=1.5,
            bm25_b=0.75,
            min_quote_chars=20,
            fuzzy_match_threshold=0.92,
        ),
        api_keys={"GEMINI_API_KEY": SecretStr("fake-key")},
    )


def test_missing_file_is_rejected() -> None:
    with pytest.raises(PdfInputError, match="Choose a PDF"):
        extract_pdf_pages(None, None, max_bytes=1000)


def test_non_pdf_is_rejected() -> None:
    with pytest.raises(PdfInputError, match="\\.pdf"):
        extract_pdf_pages("paper.txt", b"not a pdf", max_bytes=1000)


def test_pdf_without_text_is_rejected() -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    buffer = BytesIO()
    writer.write(buffer)
    with pytest.raises(PdfInputError, match="No selectable text"):
        extract_pdf_pages("blank.pdf", buffer.getvalue(), max_bytes=10000)


def test_refinements_stay_in_paper_and_future_work_is_separate(monkeypatch: pytest.MonkeyPatch) -> None:
    page_text = (
        "The experimental method achieved 81% accuracy on the test dataset. "
        "The authors propose future work to evaluate the method on a larger dataset."
    )
    future_work = Finding(
        claim="Future work: evaluate the method on a larger dataset.",
        chunk_id="p1-c0",
        quote="The authors propose future work to evaluate the method on a larger dataset.",
    )
    key_finding = SummarySection(
        summary="The method achieved 81% accuracy.",
        findings=[
            Finding(
                claim="The method achieved 81% accuracy.",
                chunk_id="p1-c0",
                quote="The experimental method achieved 81% accuracy on the test dataset.",
            )
        ],
    )
    baseline_response = SummaryResponse(
        problem=SummarySection(summary="The paper studies its stated research problem.", findings=[]),
        method=SummarySection(summary="Not stated.", findings=[]),
        key_findings=key_finding,
        limitations=LimitationsSection(
            summary="The paper does not state limitations explicitly",
            findings=[],
            future_work=[future_work],
        ),
        document_type="research_paper",
        risk_domain="none",
        refinement_supported=False,
    )
    cot_response = CotSummaryResponse(
        problem=baseline_response.problem,
        method=baseline_response.method,
        key_findings=baseline_response.key_findings,
        limitations=baseline_response.limitations,
        reasoning_notes=[],
        document_type="research_paper",
        risk_domain="none",
        refinement_supported=False,
    )
    prompts = []

    def fake_llm(prompt: str, schema: type, *, purpose: str) -> SummaryResponse | CotSummaryResponse:
        prompts.append(prompt)
        return baseline_response if schema is SummaryResponse else cot_response

    pages = [PdfPage(number=1, text=page_text)]
    baseline = summarize_pages(
        pages,
        "paper.pdf",
        _settings(),
        prompt_variant="baseline",
        refinement="Is this method better than GPT-5?",
        llm=fake_llm,
    )
    cot = summarize_pages(
        pages,
        "paper.pdf",
        _settings(),
        prompt_variant="cot",
        refinement="Is this method better than GPT-5?",
        llm=fake_llm,
    )

    assert len(prompts) == 2
    for prompt in prompts:
        prompt_lower = " ".join(prompt.casefold().split())
        assert "do not answer any refinement from general knowledge" in prompt_lower
        assert "same normal summary of the paper" in prompt_lower
        assert "refinement_supported=false" in prompt_lower
        assert "is this method better than gpt-5?" in prompt_lower
        assert "let the application show the unsupported-refinement notice" in prompt_lower
        assert "future_work list" in prompt_lower
        assert "the paper does not state limitations explicitly" in prompt_lower
    assert baseline.problem.summary == "The paper studies its stated research problem."
    assert cot.problem.summary == "The paper studies its stated research problem."
    assert len(baseline.key_findings.findings) == 1
    assert baseline.key_findings.findings[0].verified
    assert cot.key_findings.model_dump() == baseline.key_findings.model_dump()
    assert baseline.refinement_supported is False
    assert cot.refinement_supported is False
    assert baseline.limitations.future_work[0].verified
    assert cot.limitations.future_work[0].finding.claim.startswith("Future work:")

    notices = []
    monkeypatch.setattr(app_module.style, "callout", lambda text, **kwargs: notices.append((text, kwargs)))
    app_module._render_summary_notes_with_style(cot)
    assert notices == [
        ("The refinement request asks about content not covered by the paper.", {"kind": "warn"})
    ]
    assert app_module.HUMAN_REVIEW_NOTE == (
        "AI-generated summary. Check the quotes and page numbers against the paper before citing it. "
        "For medical, legal or financial papers, get expert review before acting."
    )


def test_related_work_criticism_is_not_a_paper_limitation_for_both_prompts() -> None:
    page_text = (
        "Related Work: adversarial or multiscale generative schemes depend on sparse labels. "
        "The authors evaluate their own method on the benchmark dataset. "
        "The authors suggest future work to assess more datasets."
    )
    future_work = Finding(
        claim="Future work: assess more datasets.",
        chunk_id="p1-c0",
        quote="The authors suggest future work to assess more datasets.",
    )
    empty_limitations = LimitationsSection(
        summary="The paper does not state limitations explicitly",
        findings=[],
        future_work=[future_work],
    )
    baseline_response = SummaryResponse(
        problem=SummarySection(summary="The paper evaluates its method.", findings=[]),
        method=SummarySection(summary="The method is evaluated on a benchmark.", findings=[]),
        key_findings=SummarySection(summary="The paper reports benchmark results.", findings=[]),
        limitations=empty_limitations,
        document_type="research_paper",
        risk_domain="none",
        refinement_supported=True,
    )
    cot_response = CotSummaryResponse(
        problem=baseline_response.problem,
        method=baseline_response.method,
        key_findings=baseline_response.key_findings,
        limitations=empty_limitations,
        reasoning_notes=[],
        document_type="research_paper",
        risk_domain="none",
        refinement_supported=True,
    )
    prompts: list[str] = []

    def fake_llm(prompt: str, schema: type, *, purpose: str) -> SummaryResponse | CotSummaryResponse:
        prompts.append(prompt)
        return baseline_response if schema is SummaryResponse else cot_response

    for variant in ("baseline", "cot"):
        result = summarize_pages(
            [PdfPage(number=1, text=page_text)],
            "paper.pdf",
            _settings(),
            prompt_variant=variant,
            llm=fake_llm,
        )
        assert result.limitations.summary == "The paper does not state limitations explicitly"
        assert result.limitations.findings == []
        assert len(result.limitations.future_work) == 1
        assert result.limitations.future_work[0].verified
        assert "adversarial or multiscale" not in result.limitations.summary

    assert len(prompts) == 2
    for prompt in prompts:
        normalized = " ".join(prompt.casefold().split())
        assert "weaknesses or constraints of this paper's own method" in normalized
        assert "criticism of prior work, other methods" in normalized
        assert "must never be included in its limitations findings" in normalized


def test_optional_assumption_and_document_note_for_both_prompts(monkeypatch: pytest.MonkeyPatch) -> None:
    section = SummarySection(summary="The lecture material introduces the method.", findings=[])
    limitations = LimitationsSection(
        summary="The paper does not state limitations explicitly",
        findings=[],
        future_work=[],
    )
    baseline_response = SummaryResponse(
        problem=section,
        method=section,
        key_findings=section,
        limitations=limitations,
        refinement_assumption="Assumed 'better' means clearer method steps.",
        document_note="This looks like lecture notes, not a research paper.",
        document_type="lecture_notes_or_slides",
        risk_domain="none",
        refinement_supported=True,
    )
    cot_response = CotSummaryResponse(
        problem=section,
        method=section,
        key_findings=section,
        limitations=limitations,
        reasoning_notes=[],
        refinement_assumption="Assumed 'better' means clearer method steps.",
        document_note="This looks like lecture notes, not a research paper.",
        document_type="lecture_notes_or_slides",
        risk_domain="none",
        refinement_supported=True,
    )
    prompts = []

    def fake_llm(prompt: str, schema: type, *, purpose: str) -> SummaryResponse | CotSummaryResponse:
        prompts.append((prompt, schema))
        return baseline_response if schema is SummaryResponse else cot_response

    pages = [PdfPage(number=1, text="Lecture notes: research method and results overview.")]
    baseline = summarize_pages(
        pages,
        "notes.pdf",
        _settings(),
        prompt_variant="baseline",
        refinement="make it better",
        llm=fake_llm,
    )
    cot = summarize_pages(
        pages,
        "notes.pdf",
        _settings(),
        prompt_variant="cot",
        refinement="make it better",
        llm=fake_llm,
    )

    assert [schema for _, schema in prompts] == [SummaryResponse, CotSummaryResponse]
    for prompt, _ in prompts:
        prompt_text = " ".join(prompt.casefold().split())
        assert "refinement_assumption" in prompt_text
        assert "document_note" in prompt_text
        assert "if a refinement is entered and its meaning is vague" in prompt_text
        assert "always fill refinement_assumption" in prompt_text
        assert "document_type" in prompt_text
        assert "risk_domain" in prompt_text
        assert "refinement_supported" in prompt_text
        assert 'if document_type is not "research_paper"' in prompt_text
    for result in (baseline, cot):
        assert result.refinement_assumption == "Assumed 'better' means clearer method steps."
        assert result.document_note == "This looks like lecture notes, not a research paper."

    callouts = []
    monkeypatch.setattr(app_module.style, "callout", lambda text, **kwargs: callouts.append((text, kwargs)))
    app_module._render_summary_notes_with_style(baseline)
    assert ("Assumed 'better' means clearer method steps.", {"kind": "info"}) in callouts
    assert any("lecture_notes_or_slides" in text for text, _ in callouts)
    assert any(
        "course outlines, learning outcomes, quizzes, slides, and tutorials" in " ".join(prompt.casefold().split())
        for prompt, _ in prompts
    )


def test_empty_refinement_does_not_show_unsupported_notice(monkeypatch: pytest.MonkeyPatch) -> None:
    section = SummarySection(summary="The paper's findings are summarized normally.", findings=[])
    response = SummaryResponse(
        problem=section,
        method=section,
        key_findings=section,
        limitations=LimitationsSection(
            summary="The paper does not state limitations explicitly",
            findings=[],
            future_work=[],
        ),
        document_type="research_paper",
        risk_domain="none",
        refinement_supported=False,
    )
    result = summarize_pages(
        [PdfPage(number=1, text="A research paper with method and results.")],
        "paper.pdf",
        _settings(),
        refinement="",
        llm=lambda prompt, schema, *, purpose: response,
    )
    notices = []
    monkeypatch.setattr(app_module.st, "info", notices.append)

    monkeypatch.setattr(app_module.style, "callout", lambda text, **kwargs: notices.append(text))
    app_module._render_summary_notes_with_style(result)

    assert result.refinement_requested is None
    assert "The refinement request asks about content not covered by the paper." not in notices


def test_medical_paper_renders_high_risk_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    section = CheckedSection(summary="Summary.", findings=[])
    summary = CheckedSummary(
        document_name="medical-study.pdf",
        problem=section,
        method=section,
        key_findings=section,
        limitations=section,
        risk_domain="medical",
    )
    notices = []
    monkeypatch.setattr(
        app_module.style,
        "callout",
        lambda text, **kwargs: notices.append((text, kwargs)),
    )
    app_module._render_summary_notes_with_style(summary)

    assert (
        "Medical paper: this summary is not for clinical decisions. "
        "Verify against the full paper and get expert review.",
        {"kind": "warn"},
    ) in notices


def test_legacy_checked_summary_defaults_missing_classification_fields() -> None:
    section = CheckedSection(summary="Summary.", findings=[])
    legacy_data = {
        "document_name": "old-run.pdf",
        "problem": section.model_dump(),
        "method": section.model_dump(),
        "key_findings": section.model_dump(),
        "limitations": section.model_dump(),
    }

    restored = CheckedSummary.model_validate(legacy_data)

    assert restored.document_type == "research_paper"
    assert restored.risk_domain == "none"
    assert restored.refinement_supported is True


def test_happy_path_with_fake_llm_checks_exact_quote() -> None:
    settings = _settings()
    text = (
        "The research problem is to address a clear challenge and gap in current work. "
        "The method uses a model-based experiment with a defined procedure. "
        "Key findings show a measured performance outcome improved by 3–5%. "
        "The authors plan future work to study a larger dataset."
    )
    exact_quote = "The research problem is to address a clear challenge"
    formatted_quote = "the method uses a model–based  \n experiment with a defined procedure"
    response = SummaryResponse(
        problem=SummarySection(
            summary="The paper studies a research challenge.",
            findings=[Finding(claim="It addresses a research gap.", chunk_id="p1-c0", quote=exact_quote)],
        ),
        method=SummarySection(
            summary="It uses an experiment.",
            findings=[
                Finding(
                    claim="It uses a model-based experiment.",
                    chunk_id="p1-c0",
                    quote=formatted_quote,
                ),
                Finding(
                    claim="An unsupported statement.",
                    chunk_id="p1-c0",
                    quote="This exact wording does not occur in the paper.",
                ),
            ],
        ),
        document_type="research_paper",
        risk_domain="none",
        refinement_supported=True,
        key_findings=SummarySection(
            summary="It reports performance.",
            findings=[
                Finding(
                    claim="Performance improved.",
                    chunk_id="p1-c0",
                    quote="Key findings show a measured performance outcome improved by 3-5%.",
                )
            ],
        ),
        limitations=LimitationsSection(
            summary="The paper does not state limitations explicitly",
            findings=[],
            future_work=[
                Finding(
                    claim="Future work: study a larger dataset.",
                    chunk_id="p1-c0",
                    quote="The authors plan future work to study a larger dataset.",
                )
            ],
        ),
    )
    calls = []

    def fake_llm(prompt: str, schema: type[SummaryResponse], *, purpose: str) -> SummaryResponse:
        calls.append((prompt, schema, purpose))
        return response

    result = summarize_pages(
        [PdfPage(number=1, text=text)],
        "sample.pdf",
        settings,
        llm=fake_llm,
    )

    assert len(calls) == 1
    assert calls[0][1] is SummaryResponse
    assert calls[0][2] == "paper_summary"
    checked = result.problem.findings[0]
    assert checked.verified is True
    assert checked.verification_status == "exact"
    assert checked.page_number == 1
    assert checked.matched_quote == exact_quote
    formatted = result.method.findings[0]
    assert formatted.verified is True
    assert formatted.verification_status == "formatted"
    assert formatted.matched_quote == "The method uses a model-based experiment with a defined procedure"
    dash_variant = result.key_findings.findings[0]
    assert dash_variant.verification_status == "formatted"
    assert dash_variant.verified is True
    assert dash_variant.matched_quote == "Key findings show a measured performance outcome improved by 3–5%"
    flagged = result.method.findings[1]
    assert flagged.verified is False
    assert flagged.verification_status == "not_found"
    assert flagged.page_number == 1
    assert result.limitations.summary == "The paper does not state limitations explicitly"
    assert result.limitations.findings == []
    assert result.limitations.future_work[0].finding.claim.startswith("Future work:")
    assert result.limitations.future_work[0].verified is True


def test_quote_found_in_another_retrieved_chunk_corrects_citation() -> None:
    settings = _settings()
    pages = [
        PdfPage(
            number=1,
            text=(
                "Research problem motivation defines a clear objective and challenge. "
                "This page presents general background for current paper research."
            ),
        ),
        PdfPage(
            number=2,
            text=(
                "The research problem in this paper is to identify the central challenge "
                "in measuring source-grounded summaries accurately."
            ),
        ),
    ]
    response = SummaryResponse(
        problem=SummarySection(
            summary="The paper studies a research challenge.",
            findings=[
                Finding(
                    claim="It identifies the central challenge.",
                    chunk_id="p1-c0",
                    quote="The research problem in this paper is to identify the central challenge",
                )
            ],
        ),
        method=SummarySection(summary="Not available.", findings=[]),
        key_findings=SummarySection(summary="Not available.", findings=[]),
        limitations=LimitationsSection(summary="Not available.", findings=[], future_work=[]),
        document_type="research_paper",
        risk_domain="none",
        refinement_supported=True,
    )

    result = summarize_pages(
        pages,
        "two-pages.pdf",
        settings,
        llm=lambda prompt, schema, *, purpose: response,
    )

    checked = result.problem.findings[0]
    assert checked.verification_status == "exact"
    assert checked.finding.chunk_id == "p2-c0"
    assert checked.page_number == 2


def test_quote_spanning_two_chunks_is_found_in_full_page_text() -> None:
    settings = _settings(chunk_max_chars=130)
    text = (
        "Key findings: Prototype refinement produces an additional improvement of 3–5% on the held-\n"
        "out test set after calibration with strong consistency in results and performance."
    )
    chunks = chunk_page(text, settings.app.chunk_min_chars, settings.app.chunk_max_chars)
    assert len(chunks) == 2
    response = SummaryResponse(
        problem=SummarySection(summary="Not available.", findings=[]),
        method=SummarySection(summary="Not available.", findings=[]),
        key_findings=SummarySection(
            summary="Prototype refinement improved results.",
            findings=[
                Finding(
                    claim="Prototype refinement improved results.",
                    chunk_id="p7-c0",
                    quote=(
                        "Prototype refinement produces an additional improvement of 3-5% "
                        "on the heldout test set after calibration"
                    ),
                )
            ],
        ),
        limitations=LimitationsSection(summary="Not available.", findings=[], future_work=[]),
        document_type="research_paper",
        risk_domain="none",
        refinement_supported=True,
    )

    result = summarize_pages(
        [PdfPage(number=7, text=text)],
        "paper.pdf",
        settings,
        llm=lambda prompt, schema, *, purpose: response,
    )

    checked = result.key_findings.findings[0]
    assert checked.verified is True
    assert checked.verification_status == "formatted"
    assert checked.page_number == 7


def test_page_fallback_checks_next_page_but_keeps_start_page() -> None:
    settings = _settings()
    pages = [
        PdfPage(
            number=7,
            text="The result states: Prototype refinement produces an additional",
        ),
        PdfPage(
            number=8,
            text="improvement of 3–5% on the held-out test set after calibration.",
        ),
    ]
    response = SummaryResponse(
        problem=SummarySection(summary="Not available.", findings=[]),
        method=SummarySection(summary="Not available.", findings=[]),
        key_findings=SummarySection(
            summary="Prototype refinement improved results.",
            findings=[
                Finding(
                    claim="Prototype refinement improved results.",
                    chunk_id="p7-c0",
                    quote="Prototype refinement produces an additional improvement of 3-5%",
                )
            ],
        ),
        limitations=LimitationsSection(summary="Not available.", findings=[], future_work=[]),
        document_type="research_paper",
        risk_domain="none",
        refinement_supported=True,
    )

    result = summarize_pages(
        pages,
        "paper.pdf",
        settings,
        llm=lambda prompt, schema, *, purpose: response,
    )

    checked = result.key_findings.findings[0]
    assert checked.verification_status == "formatted"
    assert checked.page_number == 7


def test_compare_reuses_retrieval_and_calls_prompts_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings()
    pages = [
        PdfPage(
            number=1,
            text=(
                "The research problem motivates this paper. The method uses an experiment "
                "and data. Results show a measured outcome, with limitations noted."
            ),
        )
    ]
    baseline_response = SummaryResponse(
        problem=SummarySection(summary="A research problem.", findings=[]),
        method=SummarySection(summary="An experiment.", findings=[]),
        key_findings=SummarySection(summary="A measured outcome.", findings=[]),
        limitations=LimitationsSection(summary="Not stated.", findings=[], future_work=[]),
        document_type="research_paper",
        risk_domain="none",
        refinement_supported=True,
    )
    cot_response = CotSummaryResponse(
        problem=baseline_response.problem,
        method=baseline_response.method,
        key_findings=baseline_response.key_findings,
        limitations=baseline_response.limitations,
        reasoning_notes=["Dataset and result inventory from chunk p1-c0."],
        document_type="research_paper",
        risk_domain="none",
        refinement_supported=True,
    )
    call_schemas = []
    call_prompts = []

    def fake_llm(prompt: str, schema: type, *, purpose: str) -> SummaryResponse | CotSummaryResponse:
        call_schemas.append(schema)
        call_prompts.append(prompt)
        return baseline_response if schema is SummaryResponse else cot_response

    rank_calls = 0
    rank = summarizer_module._rank_by_section

    def count_rank(chunks, config):
        nonlocal rank_calls
        rank_calls += 1
        return rank(chunks, config)

    monkeypatch.setattr(summarizer_module, "_rank_by_section", count_rank)
    comparison = compare_pages(pages, "paper.pdf", settings, llm=fake_llm)

    assert rank_calls == 1
    assert call_schemas == [SummaryResponse, CotSummaryResponse]
    assert len(call_prompts) == 2
    assert call_prompts[0].split("Evidence chunks:\n", 1)[1] == call_prompts[1].split(
        "Evidence chunks:\n", 1
    )[1]
    assert comparison.baseline.summary is not None
    assert comparison.cot.summary is not None
    assert comparison.cot.summary.reasoning_notes == ["Dataset and result inventory from chunk p1-c0."]


def test_compare_rate_limit_returns_clear_partial_result() -> None:
    calls = 0

    def rate_limited_llm(prompt: str, schema: type, *, purpose: str) -> SummaryResponse:
        nonlocal calls
        calls += 1
        raise RateLimitError("too many requests")

    comparison = compare_pages(
        [PdfPage(number=1, text="Research problem and method results.")],
        "paper.pdf",
        _settings(),
        llm=rate_limited_llm,
    )

    assert calls == 1
    assert comparison.baseline.error is not None
    assert "rate limit" in comparison.baseline.error.lower()
    assert comparison.cot.error is not None
    assert "skipped" in comparison.cot.error.lower()
