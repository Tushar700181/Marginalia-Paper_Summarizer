"""BM25-grounded, single-request paper summarization and quote checking."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

from research.config import Settings
from research.evidence.bm25 import BM25, tokenize
from research.evidence.chunking import chunk_page
from research.evidence.quotes import QuoteMatch, match_quote
from research.llm import RateLimitError, call_llm
from research.models import (
    CheckedFinding,
    CheckedSection,
    CheckedSummary,
    CotSummaryResponse,
    Finding,
    LimitationsSection,
    SummaryResponse,
)
from research.pdf import PdfPage
from research.prompts import load_prompt

SECTION_QUERIES = {
    "problem": "research problem question motivation objective challenge gap",
    "method": "method methodology approach model experiment data participants procedure",
    "key_findings": "results findings outcome performance effect evidence conclusion",
    "limitations": "limitations weakness threats bias future work constraints",
}


@dataclass(frozen=True)
class ResearchChunk:
    chunk_id: str
    page_number: int
    text: str


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: ResearchChunk
    score: float


@dataclass(frozen=True)
class PreparedSummary:
    retrieved_chunks: list[ResearchChunk]
    retrieved_by_section: dict[str, list[RetrievedChunk]]
    chunks_by_id: dict[str, ResearchChunk]
    pages_by_number: dict[int, PdfPage]
    document_context: str
    total_chunks: int


@dataclass(frozen=True)
class PromptRun:
    summary: CheckedSummary | None
    elapsed_seconds: float
    error: str | None = None


@dataclass(frozen=True)
class PromptComparison:
    baseline: PromptRun
    cot: PromptRun


def _make_chunks(pages: list[PdfPage], settings: Settings) -> list[ResearchChunk]:
    chunks: list[ResearchChunk] = []
    for page in pages:
        for chunk in chunk_page(page.text, settings.app.chunk_min_chars, settings.app.chunk_max_chars):
            chunks.append(
                ResearchChunk(
                    chunk_id=f"p{page.number}-c{chunk.index}",
                    page_number=page.number,
                    text=chunk.text(page.text),
                )
            )
    return chunks


def _rank_by_section(
    chunks: list[ResearchChunk],
    settings: Settings,
) -> dict[str, list[RetrievedChunk]]:
    index = BM25(
        [tokenize(chunk.text) for chunk in chunks],
        k1=settings.app.bm25_k1,
        b=settings.app.bm25_b,
    )
    ranked: dict[str, list[RetrievedChunk]] = {}
    for section, query in SECTION_QUERIES.items():
        scores = index.score(tokenize(query))
        best = sorted(
            (i for i, score in enumerate(scores) if score > 0),
            key=lambda i: (-scores[i], i),
        )[: settings.app.chunks_per_section]
        ranked[section] = [RetrievedChunk(chunk=chunks[i], score=round(scores[i], 6)) for i in best]
    return ranked


def _render_context(ranked: dict[str, list[RetrievedChunk]]) -> str:
    blocks = []
    for section, chunks in ranked.items():
        blocks.append(f"## Evidence candidates for {section}")
        if not chunks:
            blocks.append("(No matching text chunks were retrieved.)")
        for retrieved in chunks:
            chunk = retrieved.chunk
            blocks.append(f'<document_chunk id="{chunk.chunk_id}">\n{chunk.text}\n</document_chunk>')
    return "\n\n".join(blocks)


def _match_adjacent_pages(
    quote: str,
    page_number: int,
    pages_by_number: dict[int, PdfPage],
    settings: Settings,
) -> tuple[QuoteMatch, int] | None:
    context_pages = [
        page
        for number in (page_number, page_number + 1)
        if (page := pages_by_number.get(number)) is not None
    ]
    if not context_pages:
        return None

    text_parts: list[str] = []
    page_starts: list[tuple[int, int]] = []
    offset = 0
    for page in context_pages:
        if text_parts:
            text_parts.append("\n")
            offset += 1
        page_starts.append((offset, page.number))
        text_parts.append(page.text)
        offset += len(page.text)

    match = match_quote(
        quote,
        "".join(text_parts),
        min_chars=settings.app.min_quote_chars,
        fuzzy_threshold=settings.app.fuzzy_match_threshold,
    )
    if not match.found or match.method not in {"exact", "normalised"} or match.start is None:
        return None
    match_page = page_starts[0][1]
    for start, number in page_starts:
        if match.start < start:
            break
        match_page = number
    return match, match_page


def _check_finding(
    finding: Finding,
    retrieved_chunks: list[ResearchChunk],
    chunks_by_id: dict[str, ResearchChunk],
    pages_by_number: dict[int, PdfPage],
    settings: Settings,
) -> CheckedFinding:
    cited_chunk = next(
        (chunk for chunk in retrieved_chunks if chunk.chunk_id == finding.chunk_id),
        None,
    )
    candidates = ([cited_chunk] if cited_chunk else []) + [
        chunk for chunk in retrieved_chunks if chunk.chunk_id != finding.chunk_id
    ]
    for chunk in candidates:
        match = match_quote(
            finding.quote,
            chunk.text,
            min_chars=settings.app.min_quote_chars,
            fuzzy_threshold=settings.app.fuzzy_match_threshold,
        )
        if not match.found or match.method not in {"exact", "normalised"}:
            continue
        matched_finding = (
            finding
            if chunk.chunk_id == finding.chunk_id
            else finding.model_copy(update={"chunk_id": chunk.chunk_id})
        )
        is_exact = match.method == "exact"
        return CheckedFinding(
            finding=matched_finding,
            page_number=chunk.page_number,
            verification_status="exact" if is_exact else "formatted",
            verification_note=(
                "Exact quote found in the cited chunk."
                if is_exact and chunk.chunk_id == finding.chunk_id
                else "Exact quote found in a different retrieved chunk; citation corrected."
                if is_exact
                else "Quote verified after normalizing formatting differences."
            ),
            matched_quote=match.page_text,
        )

    original_chunk = chunks_by_id.get(finding.chunk_id)
    if original_chunk:
        page_match = _match_adjacent_pages(
            finding.quote,
            original_chunk.page_number,
            pages_by_number,
            settings,
        )
        if page_match:
            match, match_page = page_match
            return CheckedFinding(
                finding=finding,
                page_number=match_page,
                verification_status="formatted",
                verification_note="Quote verified in the full text of the cited page and following page.",
                matched_quote=match.page_text,
            )
    return CheckedFinding(
        finding=finding,
        page_number=original_chunk.page_number if original_chunk else None,
        verification_status="not_found",
        verification_note="No exact or formatting-normalized match found in retrieved source chunks.",
    )


def prepare_summary(pages: list[PdfPage], settings: Settings) -> PreparedSummary:
    chunks = _make_chunks(pages, settings)
    if not chunks:
        raise ValueError("No text chunks were available to summarize.")
    ranked = _rank_by_section(chunks, settings)
    retrieved_ids = {
        retrieved.chunk.chunk_id
        for section_chunks in ranked.values()
        for retrieved in section_chunks
    }
    return PreparedSummary(
        retrieved_chunks=[
            chunk
            for chunk in chunks
            if chunk.chunk_id in retrieved_ids
        ],
        retrieved_by_section=ranked,
        chunks_by_id={chunk.chunk_id: chunk for chunk in chunks},
        pages_by_number={page.number: page for page in pages},
        document_context=_render_context(ranked),
        total_chunks=len(chunks),
    )


def summarize_prepared(
    prepared: PreparedSummary,
    document_name: str,
    settings: Settings,
    *,
    prompt_variant: str,
    refinement: str = "",
    llm: Callable[..., SummaryResponse | CotSummaryResponse] = call_llm,
) -> CheckedSummary:
    if prompt_variant not in {"baseline", "cot"}:
        raise ValueError(f"Unknown prompt variant: {prompt_variant}")
    response_schema = CotSummaryResponse if prompt_variant == "cot" else SummaryResponse
    prompt = load_prompt(
        prompt_variant,
        document_context=prepared.document_context,
        refinement=refinement.strip() or "No additional refinement requested.",
    )
    result = llm(prompt, response_schema, purpose="paper_summary")

    checked_sections = {}
    for section in SECTION_QUERIES:
        output = getattr(result, section)
        checked_sections[section] = CheckedSection(
            summary=output.summary,
            findings=[
                _check_finding(
                    finding,
                    prepared.retrieved_chunks,
                    prepared.chunks_by_id,
                    prepared.pages_by_number,
                    settings,
                )
                for finding in output.findings
            ],
            future_work=[
                _check_finding(
                    finding,
                    prepared.retrieved_chunks,
                    prepared.chunks_by_id,
                    prepared.pages_by_number,
                    settings,
                )
                for finding in output.future_work
            ]
            if isinstance(output, LimitationsSection)
            else [],
        )
    reasoning_notes = result.reasoning_notes if isinstance(result, CotSummaryResponse) else None
    return CheckedSummary(
        document_name=document_name,
        reasoning_notes=reasoning_notes,
        refinement_assumption=result.refinement_assumption,
        document_note=result.document_note,
        refinement_requested=refinement.strip() or None,
        document_type=result.document_type,
        risk_domain=result.risk_domain,
        refinement_supported=result.refinement_supported,
        **checked_sections,
    )


def summarize_pages(
    pages: list[PdfPage],
    document_name: str,
    settings: Settings,
    *,
    prompt_variant: str = "baseline",
    refinement: str = "",
    llm: Callable[..., SummaryResponse | CotSummaryResponse] = call_llm,
) -> CheckedSummary:
    """Retrieve evidence and request all four sections in one schema-validated LLM call."""
    prepared = prepare_summary(pages, settings)
    return summarize_prepared(
        prepared,
        document_name,
        settings,
        prompt_variant=prompt_variant,
        refinement=refinement,
        llm=llm,
    )


def compare_pages(
    pages: list[PdfPage],
    document_name: str,
    settings: Settings,
    *,
    refinement: str = "",
    llm: Callable[..., SummaryResponse | CotSummaryResponse] = call_llm,
) -> PromptComparison:
    """Retrieve once, then call baseline and CoT sequentially with identical evidence."""
    prepared = prepare_summary(pages, settings)
    return compare_prepared(
        prepared,
        document_name,
        settings,
        refinement=refinement,
        llm=llm,
    )


def compare_prepared(
    prepared: PreparedSummary,
    document_name: str,
    settings: Settings,
    *,
    refinement: str = "",
    llm: Callable[..., SummaryResponse | CotSummaryResponse] = call_llm,
    on_call: Callable[[str], None] | None = None,
) -> PromptComparison:
    """Run baseline and CoT sequentially over an already-prepared evidence set."""
    def run_variant(variant: str) -> PromptRun:
        started = perf_counter()
        try:
            if on_call:
                on_call(variant)
            summary = summarize_prepared(
                prepared,
                document_name,
                settings,
                prompt_variant=variant,
                refinement=refinement,
                llm=llm,
            )
        except RateLimitError:
            elapsed = perf_counter() - started
            label = "Baseline" if variant == "baseline" else "Chain of Thought"
            return PromptRun(
                summary=None,
                elapsed_seconds=elapsed,
                error=f"Gemini rate limit reached during the {label} call. Wait before retrying.",
            )
        return PromptRun(summary=summary, elapsed_seconds=perf_counter() - started)

    baseline = run_variant("baseline")
    if baseline.error:
        cot = PromptRun(
            summary=None,
            elapsed_seconds=0,
            error="Chain of Thought call skipped because the baseline call hit Gemini's rate limit.",
        )
    else:
        cot = run_variant("cot")
    return PromptComparison(baseline=baseline, cot=cot)
