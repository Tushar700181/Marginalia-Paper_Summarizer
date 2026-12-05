from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import streamlit as st
from dotenv import dotenv_values

from research.config import (
    DEFAULT_GEMINI_MODEL,
    PROJECT_ROOT,
    ConfigError,
    load_settings,
)
from research.llm import LLMError, RateLimitError
from research.log import setup_logging
from research.models import (
    CheckedFinding,
    CheckedSummary,
    CotSummaryResponse,
    SummaryResponse,
)
from research.pdf import PdfInputError, extract_pdf_pages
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


def _configured_model() -> str:
    env_file = Path(os.environ.get("PAPER_SUMMARIZER_ENV_FILE", PROJECT_ROOT / ".env"))
    file_values = dotenv_values(env_file) if env_file.is_file() else {}
    return (os.environ.get("GEMINI_MODEL") or file_values.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()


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


def _render_summary_notes(summary: CheckedSummary) -> None:
    if summary.document_note:
        st.warning(summary.document_note)
    if summary.refinement_assumption:
        st.info(summary.refinement_assumption)


def _render_refinement_notice(summary: CheckedSummary) -> None:
    if summary.refinement_requested and any(
        "this is not covered by the paper" in getattr(summary, section_name).summary.casefold()
        for section_name in SECTION_LABELS
    ):
        st.info("The refinement request asks about content not covered by the paper.")


def _render_finding(checked: CheckedFinding, *, claim_prefix: str = "") -> None:
    claim = checked.finding.claim
    if claim_prefix and not claim.casefold().startswith(f"{claim_prefix.casefold()}:"):
        claim = f"{claim_prefix}: {claim}"
    status = {
        "exact": "exact",
        "formatted": "normalized",
        "not_found": "flagged",
    }[checked.verification_status]
    style.finding_card(
        claim,
        status,
        checked.page_number if checked.page_number is not None else "unknown",
        checked.finding.chunk_id,
    )
    with st.expander("Show quote"):
        style.quote_block(checked.finding.quote)
        if checked.matched_quote and checked.matched_quote != checked.finding.quote:
            st.caption(f"Matched source text: “{checked.matched_quote}”")
        st.caption(checked.verification_note)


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
        with st.container(border=True):
            style.section_header(
                label,
                section.summary,
                len(section.findings) + len(section.future_work),
            )
            for finding in section.findings:
                _render_finding(finding)
            if section.future_work:
                st.markdown("**Future work**")
                for finding in section.future_work:
                    _render_finding(finding, claim_prefix="Future work")
            _render_evidence(prepared, section_name)


def _render_summary_notes_with_style(summary: CheckedSummary) -> None:
    if summary.document_note:
        style.callout(summary.document_note, kind="warn")
    if summary.refinement_assumption:
        style.callout(summary.refinement_assumption, kind="info")
    if summary.refinement_requested and any(
        "this is not covered by the paper" in getattr(summary, section_name).summary.casefold()
        for section_name in SECTION_LABELS
    ):
        style.callout(
            "The refinement request asks about content not covered by the paper.",
            kind="warn",
        )


def _render_summary_notes(summary: CheckedSummary) -> None:
    if summary.document_note:
        st.warning(summary.document_note)
    if summary.refinement_assumption:
        st.info(summary.refinement_assumption)


def _render_refinement_notice(summary: CheckedSummary) -> None:
    if summary.refinement_requested and any(
        "this is not covered by the paper" in getattr(summary, section_name).summary.casefold()
        for section_name in SECTION_LABELS
    ):
        st.info("The refinement request asks about content not covered by the paper.")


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
    metrics = _summary_metrics(summary, elapsed_seconds)
    columns = st.columns(5)
    for column, (label, value) in zip(columns, metrics.items()):
        column.metric(label, value)


def _render_summary(
    summary: CheckedSummary,
    prepared: PreparedSummary | None,
    elapsed_seconds: float,
) -> None:
    _render_summary_notes_with_style(summary)
    _render_metrics(summary, elapsed_seconds)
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
        use_container_width=True,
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
        use_container_width=True,
    )


def _prompt_run_data(run: PromptRun) -> dict:
    return {
        "elapsed_seconds": run.elapsed_seconds,
        "error": run.error,
        "summary": run.summary.model_dump(mode="json") if run.summary else None,
    }


def _save_and_report(paper_name: str, prompt_type: str, result: dict) -> None:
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
            model_name = settings.llm.models[settings.llm.provider]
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
                    progress.write(f"Calling Gemini ({model_name}) — {label}.")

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
                progress.write(f"Calling Gemini ({model_name}).")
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
            progress.update(label="Gemini rate limit reached", state="error", expanded=True)
            st.warning("Gemini rate limit reached. Wait before retrying.")
            _save_and_report(
                paper_name,
                prompt_variant,
                {
                    "elapsed_seconds": elapsed,
                    "error": "Gemini rate limit reached. Wait before retrying.",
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


def main() -> None:
    st.set_page_config(
        page_title="AI Research Paper Summarizer",
        page_icon="📄",
        layout="wide",
    )
    style.inject_css()
    style.hero(model_name=_configured_model())

    left, right = st.columns([0.34, 0.66], gap="large")
    with left:
        with st.container(border=True):
            style.panel_title("Paper & options", "Public papers only. Text-based PDFs.")
            upload = st.file_uploader("Research paper (PDF)", type=["pdf"])
            if upload is not None:
                uploaded_bytes = upload.getvalue()
                if (
                    st.session_state.get("pdf_name") != upload.name
                    or st.session_state.get("pdf_bytes") != uploaded_bytes
                ):
                    st.session_state["paper_public_confirmation"] = False
                    st.session_state.pop("summary", None)
                    st.session_state.pop("comparison", None)
                    st.session_state.pop("prepared", None)
                st.session_state["pdf_name"] = upload.name
                st.session_state["pdf_bytes"] = uploaded_bytes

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
            confirmed = st.checkbox(
                "I confirm this paper is publicly available and not confidential "
                "(the text is sent to Gemini, whose free tier may use submitted data).",
                key="paper_public_confirmation",
            )
            if not confirmed:
                st.warning("Confirm the paper is public and non-confidential before sending it to Gemini.")
            summarize_clicked = st.button(
                "Summarize",
                disabled=not confirmed,
                type="primary",
                use_container_width=True,
            )
            refine_clicked = st.button(
                "Refine summary",
                disabled=not confirmed,
                use_container_width=True,
            )

    with right:
        summary_tab, how_tab, safety_tab = st.tabs(["Summary", "How it works", "Safety & limits"])
        with summary_tab:
            if summarize_clicked or refine_clicked:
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
                style.empty_state()

        with how_tab:
            render_how_it_works("prompts")
        with safety_tab:
            render_safety()

    style.footer()


if __name__ == "__main__":
    main()
