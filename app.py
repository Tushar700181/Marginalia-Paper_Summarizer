from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import streamlit as st

from research.arxiv import fetch_arxiv_pdf
from research.config import (
    DEFAULT_GEMINI_MODEL,
    ConfigError,
    Settings,
    load_settings,
)
from research.llm import LLMError, RateLimitError
from research.log import setup_logging
from research.models import (
    CheckedAnswer,
    CheckedFinding,
    CheckedSummary,
    CotSummaryResponse,
    SummaryResponse,
)
from research.pdf import PdfInputError, extract_pdf_pages
from research.qa import ask_paper
from research.run_store import save_run
from research.summarizer import (
    PreparedSummary,
    PromptComparison,
    PromptRun,
    compare_prepared,
    prepare_summary,
    summarize_prepared,
)
from ui import style
from ui.explain import render_how_it_works, render_safety

SECTION_LABELS = {
    "problem": "Problem",
    "method": "Method",
    "key_findings": "Key findings",
    "limitations": "Limitations",
}
NUMBER_PATTERN = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)*(?:\s*[-–—]\s*\d+(?:[.,]\d+)*)?\s*%?")
DASH_TRANSLATION = str.maketrans({"–": "-", "—": "-", "−": "-", "‑": "-", "‐": "-"})
HUMAN_REVIEW_NOTE = (
    "AI-generated summary. Check the quotes and page numbers against the paper before citing it. "
    "For medical, legal or financial papers, get expert review before acting."
)


PROVIDER_NAMES = {"gemini": "Gemini", "groq": "Groq"}
# Per-browser-session caps for a public demo (DEMO_MODE=1), so one visitor
# cannot use up the shared free-tier API quota.
DEMO_LIMITS = {"summaries": 5, "questions": 15}
CONFIRM_LABEL = (
    "This paper is public and not confidential. Its text is sent to Google Gemini (or Groq), "
    "whose free tiers may use submitted data."
)


def _demo_mode() -> bool:
    return os.environ.get("DEMO_MODE", "").strip().lower() in {"1", "true", "yes"}


def _provider_label(settings: Settings) -> str:
    chain = settings.provider_chain()
    primary = chain[0]
    label = f"{PROVIDER_NAMES[primary]} ({settings.llm.models[primary]})"
    if len(chain) > 1:
        label += f", {PROVIDER_NAMES[chain[1]]} fallback ready"
    return label


def _configured_model() -> str:
    try:
        settings = load_settings()
    except ConfigError:
        return DEFAULT_GEMINI_MODEL
    chain = settings.provider_chain()
    names = [settings.llm.models[chain[0]]]
    if len(chain) > 1:
        names.append(f"{settings.llm.models[chain[1]]} fallback")
    return " · ".join(names)


def _within_limit(kind: str) -> bool:
    """Count one use of `kind`; False (with a message) once the demo cap is reached."""
    if not _demo_mode():
        return True
    used = st.session_state.get(f"used_{kind}", 0)
    if used >= DEMO_LIMITS[kind]:
        st.warning(
            f"This public demo allows {DEMO_LIMITS[kind]} {kind} per visit to stay within free API limits. "
            "Run it locally (see the README) for unlimited use."
        )
        return False
    st.session_state[f"used_{kind}"] = used + 1
    return True


def _findings(summary: CheckedSummary) -> list[CheckedFinding]:
    return [
        finding
        for section_name in SECTION_LABELS
        for finding in (
            getattr(summary, section_name).findings
            + getattr(summary, section_name).future_work
        )
    ]


def _summary_metrics(summary: CheckedSummary, elapsed_seconds: float) -> dict[str, int | str]:
    findings = _findings(summary)
    verified = sum(finding.verified for finding in findings)
    pages = {finding.page_number for finding in findings if finding.page_number is not None}
    return {
        "Findings": len(findings),
        "Verified": verified,
        "Flagged": len(findings) - verified,
        "Pages cited": len(pages),
        "Time": f"{elapsed_seconds:.2f}s",
    }


def _summary_numbers(summary: CheckedSummary) -> list[str]:
    numbers: list[str] = []
    for checked in _findings(summary):
        for text in (checked.finding.claim, checked.finding.quote):
            normalized_text = text.translate(DASH_TRANSLATION)
            for match in NUMBER_PATTERN.finditer(normalized_text):
                number = re.sub(r"\s*-\s*", "-", match.group().strip())
                number = re.sub(r"\s*%", "%", number)
                if number not in numbers:
                    numbers.append(number)
    return numbers


def _render_reasoning_notes(notes: list[str] | None) -> None:
    with st.expander("Model's reasoning steps"):
        if notes:
            for note in notes:
                st.markdown(f"- {note}")
        else:
            st.caption("No datasets, numeric results, or comparisons were identified.")


def _render_finding(checked: CheckedFinding, *, claim_prefix: str = "") -> None:
    claim = checked.finding.claim
    if claim_prefix and not claim.casefold().startswith(f"{claim_prefix.casefold()}:"):
        claim = f"{claim_prefix}: {claim}"
    status = {
        "exact": "exact",
        "formatted": "normalized",
        "not_found": "flagged",
    }[checked.verification_status]
    note = ""
    if checked.verification_status == "formatted" and "citation corrected" in checked.verification_note:
        note = "Cited chunk corrected to where the quote actually is."
    if checked.matched_quote and checked.matched_quote != checked.finding.quote:
        note += f" Text in the PDF: “{checked.matched_quote}”"
    style.finding(
        claim,
        checked.finding.quote,
        status,
        checked.page_number if checked.page_number is not None else "unknown",
        checked.finding.chunk_id,
        note.strip(),
    )


def _render_evidence(prepared: PreparedSummary | None, section_name: str) -> None:
    with st.expander("Evidence retrieved for this section"):
        retrieved = prepared.retrieved_by_section.get(section_name, []) if prepared else []
        if not retrieved:
            st.caption("No chunks were retrieved for this section.")
        for item in retrieved:
            st.caption(
                f"{item.chunk.chunk_id} · Page {item.chunk.page_number} · BM25 {item.score:.6f}"
            )


def _render_summary_sections(summary: CheckedSummary, prepared: PreparedSummary | None = None) -> None:
    for section_name, label in SECTION_LABELS.items():
        section = getattr(summary, section_name)
        with st.container():
            style.section_header(
                label,
                section.summary,
                len(section.findings) + len(section.future_work),
            )
            for finding in section.findings:
                _render_finding(finding)
            if section.future_work:
                st.markdown("##### Future work")
                for finding in section.future_work:
                    _render_finding(finding, claim_prefix="Future work")
            _render_evidence(prepared, section_name)


def _render_summary_notes_with_style(summary: CheckedSummary) -> None:
    if summary.document_type != "research_paper":
        style.callout(
            f"This does not look like a research paper ({summary.document_type}). "
            "The summary below may not be meaningful.",
            kind="warn",
        )
    if summary.document_note:
        style.callout(summary.document_note, kind="warn")
    if summary.refinement_assumption:
        style.callout(summary.refinement_assumption, kind="info")
    if summary.refinement_requested and not summary.refinement_supported:
        style.callout(
            "The refinement request asks about content not covered by the paper.",
            kind="warn",
        )
    if summary.risk_domain != "none":
        decision_domain = {
            "medical": "clinical",
            "legal": "legal",
            "financial": "financial",
        }[summary.risk_domain]
        style.callout(
            f"{summary.risk_domain.title()} paper: this summary is not for {decision_domain} "
            "decisions. Verify against the full paper and get expert review.",
            kind="warn",
        )


def _summary_markdown(summary: CheckedSummary) -> str:
    lines = [f"# {summary.document_name}", ""]
    if summary.document_note:
        lines.extend([f"> **Document note:** {summary.document_note}", ""])
    if summary.refinement_assumption:
        lines.extend([f"> **Refinement assumption:** {summary.refinement_assumption}", ""])
    if summary.reasoning_notes:
        lines.extend(["## Evidence inventory", ""])
        lines.extend(f"- {note}" for note in summary.reasoning_notes)
        lines.append("")
    for section_name, label in SECTION_LABELS.items():
        section = getattr(summary, section_name)
        lines.extend([f"## {label}", "", section.summary, ""])
        for finding in section.findings:
            lines.extend(
                [
                    f"- **{finding.finding.claim}** (Page {finding.page_number or 'unknown'}, "
                    f"chunk `{finding.finding.chunk_id}`; {finding.verification_status})",
                    f'  > "{finding.finding.quote}"',
                ]
            )
        if section.future_work:
            lines.extend(["", "### Future work", ""])
            for finding in section.future_work:
                lines.extend(
                    [
                        f"- **Future work: {finding.finding.claim}** (Page "
                        f"{finding.page_number or 'unknown'}, chunk `{finding.finding.chunk_id}`; "
                        f"{finding.verification_status})",
                        f'  > "{finding.finding.quote}"',
                    ]
                )
        lines.append("")
    lines.extend([f"_{HUMAN_REVIEW_NOTE}_", ""])
    return "\n".join(lines)


def _comparison_markdown(comparison: PromptComparison) -> str:
    lines = ["# Baseline vs Chain of Thought", ""]
    for label, run in (("Baseline", comparison.baseline), ("Chain of Thought", comparison.cot)):
        lines.extend([f"# {label}", ""])
        if run.summary:
            lines.append(_summary_markdown(run.summary))
        else:
            lines.extend([run.error or "No result returned.", ""])
    return "\n".join(lines)


def _render_metrics(summary: CheckedSummary, elapsed_seconds: float) -> None:
    style.ledger(_summary_metrics(summary, elapsed_seconds))


def _pages_cited(summary: CheckedSummary) -> dict[int, tuple[int, int]]:
    cited: dict[int, tuple[int, int]] = {}
    for finding in _findings(summary):
        if finding.page_number is None:
            continue
        ok, bad = cited.get(finding.page_number, (0, 0))
        cited[finding.page_number] = (ok + finding.verified, bad + (not finding.verified))
    return cited


def _render_page_strip(summary: CheckedSummary, prepared: PreparedSummary | None) -> None:
    if prepared is not None and prepared.pages_by_number:
        style.page_strip(max(prepared.pages_by_number), _pages_cited(summary))


def _render_summary(
    summary: CheckedSummary,
    prepared: PreparedSummary | None,
    elapsed_seconds: float,
) -> None:
    _render_summary_notes_with_style(summary)
    _render_metrics(summary, elapsed_seconds)
    _render_page_strip(summary, prepared)
    style.status_legend()
    if summary.reasoning_notes is not None:
        _render_reasoning_notes(summary.reasoning_notes)
    _render_summary_sections(summary, prepared)
    style.callout(
        HUMAN_REVIEW_NOTE,
        kind="note",
        title="Review before use.",
    )
    st.download_button(
        "Download summary (Markdown)",
        data=_summary_markdown(summary),
        file_name=f"{Path(summary.document_name).stem or 'summary'}-summary.md",
        mime="text/markdown",
        width="stretch",
    )


def _prompt_metrics(run: PromptRun) -> dict[str, str]:
    if run.summary is None:
        return {
            "Findings": "—",
            "Verified": "—",
            "Flagged": "—",
            "Not stated sections": "—",
            "Distinct numbers cited": "—",
            "Time taken": f"{run.elapsed_seconds:.2f}s",
        }
    summary = run.summary
    findings = _findings(summary)
    not_stated = [
        label
        for section_name, label in SECTION_LABELS.items()
        if any(
            phrase in getattr(summary, section_name).summary.casefold()
            for phrase in ("not stated", "does not state limitations explicitly")
        )
    ]
    return {
        "Findings": str(len(findings)),
        "Verified": str(sum(item.verified for item in findings)),
        "Flagged": str(sum(item.verification_status == "not_found" for item in findings)),
        "Not stated sections": ", ".join(not_stated) or "None",
        "Distinct numbers cited": ", ".join(_summary_numbers(summary)) or "None",
        "Time taken": f"{run.elapsed_seconds:.2f}s",
    }


def _render_comparison(
    paper_name: str,
    comparison: PromptComparison,
    prepared: PreparedSummary | None,
) -> None:
    baseline_metrics = _prompt_metrics(comparison.baseline)
    cot_metrics = _prompt_metrics(comparison.cot)
    st.subheader(paper_name)
    st.table(
        [
            {"Metric": metric, "Baseline": baseline_metrics[metric], "Chain of Thought": cot_metrics[metric]}
            for metric in baseline_metrics
        ]
    )
    style.status_legend()

    baseline_column, cot_column = st.columns(2)
    for column, title, run in (
        (baseline_column, "Baseline", comparison.baseline),
        (cot_column, "Chain of Thought", comparison.cot),
    ):
        with column:
            st.markdown(f"### {title}")
            if run.error:
                st.warning(run.error)
            elif run.summary:
                _render_summary_notes_with_style(run.summary)
                if title == "Chain of Thought":
                    _render_reasoning_notes(run.summary.reasoning_notes)
                _render_summary_sections(run.summary, prepared)
                style.callout(HUMAN_REVIEW_NOTE, kind="note", title="Review before use.")
    st.download_button(
        "Download summary (Markdown)",
        data=_comparison_markdown(comparison),
        file_name=f"{Path(paper_name).stem or 'paper'}-comparison.md",
        mime="text/markdown",
        width="stretch",
    )


def _prompt_run_data(run: PromptRun) -> dict:
    return {
        "elapsed_seconds": run.elapsed_seconds,
        "error": run.error,
        "summary": run.summary.model_dump(mode="json") if run.summary else None,
    }


def _save_and_report(paper_name: str, prompt_type: str, result: dict) -> None:
    if _demo_mode():  # the hosted demo keeps no files
        return
    try:
        output_path = save_run(paper_name, prompt_type, result)
    except OSError as exc:
        st.error(f"Could not save this run: {exc}")
    else:
        st.caption(f"Saved run: {output_path.name}")


def _quote_totals(summaries: list[CheckedSummary]) -> tuple[int, int, int]:
    findings = [finding for summary in summaries for finding in _findings(summary)]
    verified = sum(finding.verified for finding in findings)
    return len(findings), verified, len(findings) - verified


def _run_pipeline(
    action: str,
    prompt_variant: str,
    refinement: str,
    paper_name: str,
    pdf_name: str | None,
    pdf_bytes: bytes | None,
    *,
    llm: Callable[..., SummaryResponse | CotSummaryResponse] | None = None,
) -> tuple[CheckedSummary | None, PromptComparison | None, PreparedSummary | None, float]:
    summary = None
    comparison = None
    prepared = None
    elapsed = 0.0
    pipeline_started = perf_counter()
    with st.status("Preparing the paper...", expanded=True) as progress:
        try:
            settings = load_settings()
            setup_logging(settings.logging_level, settings.secret_values())
            model_name = _provider_label(settings)
            pages = extract_pdf_pages(pdf_name, pdf_bytes, max_bytes=settings.app.max_pdf_bytes)
            progress.write(f"Extracted text from {len(pages)} pages.")
            progress.update(label=f"Extracted text from {len(pages)} pages", state="running")

            prepared = prepare_summary(pages, settings)
            progress.write(f"Split into {prepared.total_chunks} chunks.")
            progress.update(label=f"Split into {prepared.total_chunks} chunks", state="running")
            retrieved_count = sum(len(items) for items in prepared.retrieved_by_section.values())
            section_count = len(prepared.retrieved_by_section)
            progress.write(f"Retrieved {retrieved_count} top chunks across {section_count} sections.")
            progress.update(label=f"Retrieved top chunks for {section_count} sections", state="running")

            if prompt_variant == "compare":
                def report_call(variant: str) -> None:
                    label = "Baseline" if variant == "baseline" else "Chain of Thought"
                    progress.write(f"Calling {model_name} — {label}.")

                if llm is None:
                    comparison = compare_prepared(
                        prepared,
                        paper_name,
                        settings,
                        refinement=refinement if action == "refine" else "",
                        on_call=report_call,
                    )
                else:
                    comparison = compare_prepared(
                        prepared,
                        paper_name,
                        settings,
                        refinement=refinement if action == "refine" else "",
                        on_call=report_call,
                        llm=llm,
                    )
                summaries = [
                    run.summary
                    for run in (comparison.baseline, comparison.cot)
                    if run.summary is not None
                ]
            else:
                variant = "cot" if prompt_variant == "cot" else "baseline"
                progress.write(f"Calling {model_name}.")
                if llm is None:
                    summary = summarize_prepared(
                        prepared,
                        paper_name,
                        settings,
                        prompt_variant=variant,
                        refinement=refinement if action == "refine" else "",
                    )
                else:
                    summary = summarize_prepared(
                        prepared,
                        paper_name,
                        settings,
                        prompt_variant=variant,
                        refinement=refinement if action == "refine" else "",
                        llm=llm,
                    )
                summaries = [summary]

            elapsed = perf_counter() - pipeline_started
            finding_count, verified_count, flagged_count = _quote_totals(summaries)
            progress.update(
                label=(
                    f"Verified {verified_count}/{finding_count} quotes: "
                    f"{verified_count} verified, {flagged_count} flagged"
                ),
                state="complete",
                expanded=False,
            )
        except RateLimitError:
            elapsed = perf_counter() - pipeline_started
            progress.update(label="LLM rate limit reached", state="error", expanded=True)
            st.warning("The free LLM rate limit was reached. Wait a minute before retrying.")
            _save_and_report(
                paper_name,
                prompt_variant,
                {
                    "elapsed_seconds": elapsed,
                    "error": "LLM rate limit reached. Wait before retrying.",
                },
            )
        except (ConfigError, PdfInputError, ValueError, LLMError) as exc:
            elapsed = perf_counter() - pipeline_started
            progress.update(label="Could not complete the summary", state="error", expanded=True)
            st.error(str(exc))
            if isinstance(exc, LLMError):
                _save_and_report(
                    paper_name,
                    prompt_variant,
                    {"elapsed_seconds": elapsed, "error": str(exc)},
                )
    return summary, comparison, prepared, elapsed


def _set_paper(name: str, content: bytes) -> None:
    """Store the chosen paper; a different paper clears old results and the confirmation."""
    if st.session_state.get("pdf_name") != name or st.session_state.get("pdf_bytes") != content:
        st.session_state["paper_public_confirmation"] = False
        for key in ("summary", "comparison", "prepared", "answers", "qa_prepared"):
            st.session_state.pop(key, None)
    st.session_state["pdf_name"] = name
    st.session_state["pdf_bytes"] = content


EXAMPLE_PAPERS = [
    ("Attention Is All You Need", "The Transformer, 2017", "1706.03762"),
    ("BERT", "Language model pre-training, 2018", "1810.04805"),
    ("ResNet", "Deep residual learning, 2015", "1512.03385"),
]


def _load_arxiv(text: str, *, summarize: bool = False) -> bool:
    try:
        settings = load_settings()
        with st.spinner("Downloading from arxiv.org..."):
            name, content = fetch_arxiv_pdf(text, max_bytes=settings.app.max_pdf_bytes)
    except (ConfigError, PdfInputError) as exc:
        st.error(str(exc))
        return False
    # Widgets such as the confirmation checkbox may already be drawn in this run, and their
    # state can't be changed after that, so the paper is applied at the start of the next run.
    st.session_state["_pending_arxiv"] = (name, content)
    st.session_state["_auto_summarize"] = summarize
    st.rerun()
    return True


def _apply_pending_arxiv() -> None:
    pending = st.session_state.pop("_pending_arxiv", None)
    if pending:
        name, content = pending
        _set_paper(name, content)
        # arXiv papers are public by definition, so the confirmation is satisfied.
        st.session_state["paper_public_confirmation"] = True
        st.session_state["from_arxiv"] = name


def _render_examples() -> None:
    columns = st.columns(len(EXAMPLE_PAPERS), gap="small")
    for column, (title, authors, arxiv_id) in zip(columns, EXAMPLE_PAPERS, strict=True):
        with column:
            if st.button(f"**{title}**  \n{authors}  \n*Summarize this paper*", key=f"example_{arxiv_id}", width="stretch"):
                _load_arxiv(arxiv_id, summarize=True)


def _render_paper_input() -> None:
    upload_tab, arxiv_tab = st.tabs(["Upload PDF", "From arXiv"])
    with upload_tab:
        upload = st.file_uploader("Research paper (PDF)", type=["pdf"])
        if upload is not None:
            _set_paper(upload.name, upload.getvalue())
    with arxiv_tab:
        arxiv_text = st.text_input("arXiv ID or link", placeholder="1706.03762 or https://arxiv.org/abs/1706.03762")
        if st.button("Fetch from arXiv", width="stretch"):
            _load_arxiv(arxiv_text)
    if st.session_state.get("pdf_name"):
        source = " (from arXiv)" if st.session_state.get("from_arxiv") == st.session_state["pdf_name"] else ""
        st.caption(f"Selected paper: **{st.session_state['pdf_name']}**{source}")


def _qa_prepared() -> PreparedSummary | None:
    """Chunks for Q&A: reuse the summary's, or build them from the PDF (no LLM call)."""
    prepared = st.session_state.get("prepared") or st.session_state.get("qa_prepared")
    if prepared is not None:
        return prepared
    settings = load_settings()
    pages = extract_pdf_pages(
        st.session_state.get("pdf_name"),
        st.session_state.get("pdf_bytes"),
        max_bytes=settings.app.max_pdf_bytes,
    )
    prepared = prepare_summary(pages, settings)
    st.session_state["qa_prepared"] = prepared
    return prepared


def _render_answer(answer: CheckedAnswer) -> None:
    with st.container():
        st.markdown(f"#### {answer.question}")
        if answer.answerable:
            style.reading_text(answer.answer)
        else:
            style.callout(answer.answer, kind="warn", title="Not answered by the paper.")
        for finding in answer.findings:
            _render_finding(finding)
        with st.expander("Evidence retrieved for this question"):
            if not answer.evidence:
                st.caption("No chunks matched the question.")
            for chunk_id, page, score in answer.evidence:
                st.caption(f"{chunk_id} · Page {page} · BM25 {score:.6f}")


def _render_ask_tab(confirmed: bool) -> None:
    style.panel_title(
        "Ask the paper",
        "Questions are answered only from the paper's text. Every supporting quote is checked against the PDF.",
    )
    if not st.session_state.get("pdf_name"):
        st.caption("Choose a paper first: upload one or pick an example on the Summary tab.")
        return
    with st.form("ask_form", clear_on_submit=True, border=False):
        question = st.text_input(
            "Your question",
            placeholder="For example: Which datasets were used for evaluation?",
        )
        asked = st.form_submit_button("Ask", type="primary", disabled=not confirmed)
    if not confirmed:
        st.caption("Confirm the paper is public (left panel) to ask questions.")
    if asked and question.strip() and _within_limit("questions"):
        try:
            prepared = _qa_prepared()
            settings = load_settings()
            setup_logging(settings.logging_level, settings.secret_values())
            with st.spinner(f"Retrieving evidence and asking {_provider_label(settings)}..."):
                answer = ask_paper(prepared, question, settings)
        except RateLimitError:
            st.warning("The free LLM rate limit was reached. Wait a minute before asking again.")
        except (ConfigError, PdfInputError, ValueError, LLMError) as exc:
            st.error(str(exc))
        else:
            st.session_state.setdefault("answers", []).insert(0, answer)
    for answer in st.session_state.get("answers", []):
        _render_answer(answer)


def main() -> None:
    st.set_page_config(
        page_title="Marginalia · Research Paper Summarizer",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="auto",
    )
    style.inject_css()
    _apply_pending_arxiv()
    model_name = _configured_model()
    masthead = st.empty()  # filled at the end, once we know whether there are results

    with st.sidebar:
        st.markdown("### Paper")
        _render_paper_input()

        prompt_labels = {
            "Baseline": "One direct, evidence-grounded summary.",
            "Chain of Thought": "Lists datasets, numbers and comparisons before selecting findings.",
            "Compare both": "Runs both prompts on the same retrieved chunks.",
        }
        selected_prompt = st.selectbox("Prompt", list(prompt_labels))
        st.caption(prompt_labels[selected_prompt])
        prompt_variant = {
            "Baseline": "baseline",
            "Chain of Thought": "cot",
            "Compare both": "compare",
        }[selected_prompt]
        refinement = st.text_area(
            "Refine (optional)",
            placeholder="For example: emphasize the study design.",
            height=90,
        )
        confirmed = st.checkbox(CONFIRM_LABEL, key="paper_public_confirmation")
        summarize_clicked = st.button(
            "Summarize",
            disabled=not confirmed,
            type="primary",
            width="stretch",
        )
        # An example paper card both loads the paper and starts the summary.
        summarize_clicked = st.session_state.pop("_auto_summarize", False) or summarize_clicked
        refine_clicked = st.button(
            "Refine summary",
            disabled=not confirmed,
            width="stretch",
        )
        if _demo_mode():
            st.caption(
                f"Public demo: up to {DEMO_LIMITS['summaries']} summaries and "
                f"{DEMO_LIMITS['questions']} questions per visit."
            )

    summary_tab, ask_tab, how_tab, safety_tab = st.tabs(
        ["Summary", "Ask the paper", "How it works", "Safety & limits"]
    )
    with summary_tab:
        if (summarize_clicked or refine_clicked) and _within_limit("summaries"):
            action = "refine" if refine_clicked else "summarize"
            result, comparison, prepared, elapsed = _run_pipeline(
                action,
                prompt_variant,
                refinement,
                st.session_state.get("pdf_name", "Research paper"),
                st.session_state.get("pdf_name"),
                st.session_state.get("pdf_bytes"),
            )
            st.session_state.pop("summary", None)
            st.session_state.pop("comparison", None)
            if result:
                st.session_state["summary"] = result
                st.session_state["prepared"] = prepared
                _save_and_report(
                    result.document_name,
                    prompt_variant,
                    {"elapsed_seconds": elapsed, "summary": result.model_dump(mode="json")},
                )
            if comparison:
                st.session_state["comparison"] = comparison
                st.session_state["prepared"] = prepared
                _save_and_report(
                    st.session_state.get("pdf_name", "Research paper"),
                    "compare",
                    {
                        "baseline": _prompt_run_data(comparison.baseline),
                        "cot": _prompt_run_data(comparison.cot),
                    },
                )
            st.session_state["elapsed_seconds"] = elapsed

        comparison = st.session_state.get("comparison")
        summary = st.session_state.get("summary")
        prepared = st.session_state.get("prepared")
        if comparison is not None:
            _render_comparison(
                st.session_state.get("pdf_name", "Research paper"),
                comparison,
                prepared,
            )
        elif summary is not None:
            _render_summary(summary, prepared, st.session_state.get("elapsed_seconds", 0.0))
        else:
            if st.session_state.get("pdf_name"):
                style.callout(
                    f"Ready: {st.session_state['pdf_name']}. Press Summarize in the panel on the left.",
                    kind="info",
                )
            style.empty_state()
            _render_examples()

    with ask_tab:
        _render_ask_tab(confirmed)
    with how_tab:
        render_how_it_works("prompts")
    with safety_tab:
        render_safety()

    with masthead:
        has_results = any(st.session_state.get(k) for k in ("summary", "comparison", "answers"))
        style.hero(model_name=model_name, compact=has_results)
    style.footer(model_name)


if __name__ == "__main__":
    main()
