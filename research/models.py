"""Structured model output and quote-verification result types."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class SummarySection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str
    findings: list[Finding]


class LimitationsSection(SummarySection):
    future_work: list[Finding]


class SummaryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    problem: SummarySection
    method: SummarySection
    key_findings: SummarySection
    limitations: LimitationsSection
    refinement_assumption: str | None = None
    document_note: str | None = None
    document_type: Literal[
        "research_paper",
        "review_or_survey",
        "lecture_notes_or_slides",
        "other",
    ]
    risk_domain: Literal["none", "medical", "legal", "financial"]
    refinement_supported: bool


class CotSummaryResponse(SummaryResponse):
    reasoning_notes: list[str]


class CheckedFinding(BaseModel):
    finding: Finding
    page_number: int | None
    verification_status: Literal["exact", "formatted", "not_found"]
    verification_note: str
    matched_quote: str | None = None

    @property
    def verified(self) -> bool:
        return self.verification_status != "not_found"


class CheckedSection(BaseModel):
    summary: str
    findings: list[CheckedFinding]
    future_work: list[CheckedFinding] = Field(default_factory=list)


class CheckedSummary(BaseModel):
    document_name: str
    problem: CheckedSection
    method: CheckedSection
    key_findings: CheckedSection
    limitations: CheckedSection
    reasoning_notes: list[str] | None = None
    refinement_assumption: str | None = None
    document_note: str | None = None
    refinement_requested: str | None = None
    document_type: Literal[
        "research_paper",
        "review_or_survey",
        "lecture_notes_or_slides",
        "other",
    ] = "research_paper"
    risk_domain: Literal["none", "medical", "legal", "financial"] = "none"
    refinement_supported: bool = True


class AnswerResponse(BaseModel):
    """Model output for one "Ask the paper" question."""

    model_config = ConfigDict(extra="forbid")

    answerable: bool
    answer: str
    findings: list[Finding]


class CheckedAnswer(BaseModel):
    question: str
    answerable: bool
    answer: str
    findings: list[CheckedFinding]
    evidence: list[tuple[str, int, float]]  # (chunk id, page, BM25 score) sent to the model
