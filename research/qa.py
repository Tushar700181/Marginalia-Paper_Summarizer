"""Ask the paper: answer one question from BM25-retrieved chunks, with checked quotes.

Reuses the summary pipeline's chunks and quote checker, so every supporting quote
is verified against the PDF text in plain Python, exactly like summary findings.
"""

from __future__ import annotations

from collections.abc import Callable

from research.config import Settings
from research.evidence.bm25 import BM25, tokenize
from research.llm import call_llm
from research.models import AnswerResponse, CheckedAnswer
from research.prompts import load_prompt
from research.summarizer import PreparedSummary, ResearchChunk, check_finding

MAX_QUESTION_CHARS = 500


def retrieve_for_question(
    prepared: PreparedSummary,
    question: str,
    settings: Settings,
) -> list[tuple[ResearchChunk, float]]:
    chunks = list(prepared.chunks_by_id.values())
    index = BM25([tokenize(chunk.text) for chunk in chunks], k1=settings.app.bm25_k1, b=settings.app.bm25_b)
    scores = index.score(tokenize(question))
    best = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: (-scores[i], i))
    return [(chunks[i], round(scores[i], 6)) for i in best[: settings.app.chunks_per_question]]


def ask_paper(
    prepared: PreparedSummary,
    question: str,
    settings: Settings,
    *,
    llm: Callable[..., AnswerResponse] = call_llm,
) -> CheckedAnswer:
    question = " ".join(question.split())
    if not question:
        raise ValueError("Type a question about the paper first.")
    if len(question) > MAX_QUESTION_CHARS:
        raise ValueError(f"Keep the question under {MAX_QUESTION_CHARS} characters.")

    retrieved = retrieve_for_question(prepared, question, settings)
    evidence = [(chunk.chunk_id, chunk.page_number, score) for chunk, score in retrieved]
    if not retrieved:
        return CheckedAnswer(
            question=question,
            answerable=False,
            answer="None of the paper's text matches the words in this question. Try rephrasing it with terms the paper uses.",
            findings=[],
            evidence=[],
        )

    context = "\n\n".join(
        f'<document_chunk id="{chunk.chunk_id}">\n{chunk.text}\n</document_chunk>' for chunk, _ in retrieved
    )
    prompt = load_prompt("ask", question=question, document_context=context)
    result = llm(prompt, AnswerResponse, purpose="ask_paper")
    chunks = [chunk for chunk, _ in retrieved]
    findings = [
        check_finding(finding, chunks, prepared.chunks_by_id, prepared.pages_by_number, settings)
        for finding in (result.findings if result.answerable else [])
    ]
    return CheckedAnswer(
        question=question,
        answerable=result.answerable,
        answer=result.answer,
        findings=findings,
        evidence=evidence,
    )
