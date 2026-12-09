"""'How it works' and 'Safety & limits' tabs."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from ui import diagrams
from ui.style import pipeline_strip, status_legend


def _read_prompt(prompts_dir: Path, name: str) -> str:
    path = prompts_dir / f"{name}.txt"
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return f"(Could not read {path})"


def render_how_it_works(prompts_dir: str | Path = "prompts") -> None:
    prompts_dir = Path(prompts_dir)

    st.markdown("#### Pipeline")
    st.markdown("The model never sees the whole paper, only the chunks retrieved for each section.")
    pipeline_strip()
    with st.expander("Diagram"):
        st.graphviz_chart(diagrams.pipeline_dot(), width="content")

    st.markdown("#### Retrieval")
    st.markdown(
        "Each page is split into chunks whose ids keep the page number (`p4-c2`). BM25 ranks the chunks "
        "four times, once per section, with a section-specific query, and keeps the top few for each. "
        "*Ask the paper* does the same with your question as the query.\n\n"
        "Why BM25 and not embeddings: no extra API calls or vector database, it is instant on a single "
        "paper, and the scores are easy to inspect. The trade-off is that it matches words, not meaning."
    )

    st.markdown("#### Two prompts")
    st.markdown(
        "Both prompts get the same retrieved chunks. **Baseline** writes the summary directly. "
        "**Chain of Thought** first lists every dataset, number and comparison it can find (with chunk ids "
        "and quotes), then picks the findings. *Compare both* runs them side by side."
    )
    left, right = st.columns(2, gap="large")
    with left:
        st.graphviz_chart(diagrams.baseline_flow_dot(), width="content")
        with st.expander("Baseline prompt"):
            st.code(_read_prompt(prompts_dir, "baseline"), language="text", wrap_lines=True)
    with right:
        st.graphviz_chart(diagrams.cot_flow_dot(), width="content")
        with st.expander("Chain of Thought prompt"):
            st.code(_read_prompt(prompts_dir, "cot"), language="text", wrap_lines=True)
    st.caption("Words starting with $ in the prompts are filled in at run time with the chunks and your refinement.")

    st.markdown("#### Quote checking")
    st.markdown(
        "The model has to copy each quote word for word. Python then looks for it in the cited chunk, "
        "then in the other retrieved chunks (correcting the citation), then across the cited page and the "
        "next one. Matching ignores differences in spacing, quote marks and dashes, but not in words or numbers."
    )
    st.graphviz_chart(diagrams.verification_dot(), width="content")
    status_legend()


def render_safety() -> None:
    st.markdown("#### What is checked")
    st.markdown(
        "- Every quote is searched for in the paper's own text\n"
        "- Every finding shows its page number and chunk id\n"
        "- Missing evidence is reported as *not stated*, not guessed\n"
        "- Refinements and questions the paper can't answer are flagged, not answered from general knowledge\n"
        "- Wrong file types, damaged, password-protected and scanned PDFs are rejected with a clear message"
    )
    st.markdown("#### What is not checked")
    st.markdown(
        "- Whether a real quote actually **supports** its claim\n"
        "- Tables and figures: only text is read, and many key results live in tables\n"
        "- Scanned PDFs: there is no OCR\n"
        "- Retrieval can miss a section when the paper uses unusual wording\n"
        "- Results vary between runs, since the model is not deterministic"
    )
    st.markdown("#### Privacy")
    st.markdown(
        "Paper text is sent to Google Gemini, or to Groq if Gemini is rate-limited. Free tiers may use "
        "submitted data, so only use public, non-confidential papers; you confirm this before every run. "
        "API keys live in a local `.env` file or the host's secret store and are masked in logs."
    )
    st.markdown("#### Human review")
    st.markdown(
        "Treat the output as a reading aid, not a source. Check quotes and pages before citing. For medical, "
        "legal or financial papers, get expert review before acting on anything."
    )
