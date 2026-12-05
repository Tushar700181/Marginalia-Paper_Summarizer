"""'How it works' and 'Safety & limits' tabs."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from ui import diagrams
from ui.style import callout, panel_title, pipeline_strip, status_legend


def _read_prompt(prompts_dir: Path, name: str) -> str:
    path = prompts_dir / f"{name}.txt"
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return f"(Could not read {path})"


def render_how_it_works(prompts_dir: str | Path = "prompts") -> None:
    prompts_dir = Path(prompts_dir)

    panel_title("The pipeline", "Six steps from PDF to a checked summary. The model only ever sees chunks of your paper.")
    pipeline_strip()
    st.graphviz_chart(diagrams.pipeline_dot(), use_container_width=False)

    st.markdown("")
    panel_title(
        "Two prompts, two ways of thinking",
        "Both prompts get the same retrieved chunks. Chain of Thought adds an explicit reasoning step before it writes.",
    )
    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        st.markdown("#### Baseline")
        st.caption("Read the evidence, then write the summary directly.")
        st.graphviz_chart(diagrams.baseline_flow_dot(), use_container_width=False)
        with st.expander("Read the full baseline prompt"):
            st.code(_read_prompt(prompts_dir, "baseline"), language="text", wrap_lines=True)
    with right, st.container(border=True):
        st.markdown("#### Chain of Thought")
        st.caption("List every dataset, number and comparison first, then choose and place the main findings.")
        st.graphviz_chart(diagrams.cot_flow_dot(), use_container_width=False)
        with st.expander("Read the full Chain of Thought prompt"):
            st.code(_read_prompt(prompts_dir, "cot"), language="text", wrap_lines=True)
    callout(
        "Words starting with $ in the prompts (such as $document_context and $refinement) are variables. "
        "The app fills them in with the retrieved chunks and your refinement request at run time.",
        kind="note",
        title="Prompt variables.",
    )
    callout(
        "The evidence inventory makes datasets, numeric results, and comparisons explicit before the "
        "summary findings are selected. Compare both prompts on the same retrieved chunks.",
        kind="info",
        title="Why Chain of Thought?",
    )

    st.markdown("")
    panel_title("Retrieval (the RAG part)", "Why the model sees only a few chunks instead of the whole paper.")
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1, st.container(border=True):
        st.markdown("**Page-aware chunks**")
        st.caption("Each page is split into small chunks. Chunk ids retain their source page so citations point back to the PDF.")
    with c2, st.container(border=True):
        st.markdown("**BM25 per section**")
        st.caption("Keyword ranking runs four times, once each for Problem, Method, Key findings and Limitations, and keeps the best chunks for each.")
    with c3, st.container(border=True):
        st.markdown("**Why BM25, not embeddings**")
        st.caption("No extra API calls or vector database, instant on one paper, and easy to inspect. Trade-off: it matches words, not meaning.")

    st.markdown("")
    panel_title("How every quote is checked", "The model must quote the paper word for word. Python then looks for that quote.")
    st.graphviz_chart(diagrams.verification_dot(), use_container_width=False)
    status_legend()


def render_safety() -> None:
    panel_title("Safety & limits", "What this prototype guarantees, and what it does not.")
    a, b = st.columns(2, gap="large")
    with a, st.container(border=True):
        st.markdown("#### ✓ What is checked")
        st.markdown(
            "- Every quote is searched for in the paper's own text\n"
            "- Every finding shows its page number and chunk id\n"
            "- Missing evidence is reported as *not stated*, not guessed\n"
            "- Refinements outside the paper are refused, not answered from general knowledge\n"
            "- Missing, wrong-type and scanned files are rejected with a clear message"
        )
    with b, st.container(border=True):
        st.markdown("#### ⚠ What is not checked")
        st.markdown(
            "- Whether a real quote actually **supports** its claim\n"
            "- Tables and figures: only text is read, and many key results live in tables\n"
            "- Scanned PDFs: no OCR\n"
            "- Retrieval can miss a section when the paper uses unusual wording\n"
            "- Results vary between runs: the model is not deterministic"
        )
    c, d = st.columns(2, gap="large")
    with c, st.container(border=True):
        st.markdown("#### Privacy")
        st.caption(
            "Paper text is sent to Google Gemini. The free tier may use submitted data, so only public, "
            "non-confidential papers are allowed, and you confirm this before every run. The API key stays in a local .env file."
        )
    with d, st.container(border=True):
        st.markdown("#### Human review")
        st.caption(
            "Treat the summary as a reading aid, not a source. Check quotes and pages before citing. "
            "For medical, legal or financial papers, get expert review before acting on anything."
        )
