"""Small presentation helpers: a plain stylesheet and a few HTML snippets.

Everything here only formats values it is given; nothing is computed or invented.
The look is deliberately quiet (system fonts, one accent colour, no decoration):
it is a reading tool, so the paper's text and the quotes should carry the page.
"""

from __future__ import annotations

import html

import streamlit as st

_CSS = """
<style>
html, body, [class*="css"], p, li, label, input, textarea, button {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1100px; }
header[data-testid="stHeader"] { background: transparent; }
h1, h2, h3 { letter-spacing: 0; }

.ps-header { border-bottom: 1px solid #e3e3e3; padding-bottom: 0.9rem; margin-bottom: 1.2rem; }
.ps-header h1 { font-size: 1.6rem; font-weight: 650; margin: 0 0 0.25rem; padding: 0; color: #1d1d1f; }
.ps-header p { margin: 0; color: #555; font-size: 0.95rem; }
.ps-header a { color: #1f4e79; }

.ps-panel-title { font-size: 1.05rem; font-weight: 600; margin: 0.2rem 0 0.1rem; color: #1d1d1f; }
.ps-panel-sub { color: #666; font-size: 0.88rem; margin-bottom: 0.6rem; }

.ps-section-name { font-size: 1.15rem; font-weight: 600; color: #1d1d1f; margin-top: 0.4rem; }
.ps-section-summary { color: #333; line-height: 1.6; margin: 0.3rem 0 0.6rem; }

.ps-finding { margin: 0.7rem 0 0.1rem; line-height: 1.5; color: #1d1d1f; }
.ps-finding .meta { font-size: 0.8rem; color: #777; margin-top: 0.15rem; }
.ps-finding .meta code { font-size: 0.78rem; background: none; color: #777; padding: 0; }
.ps-ok { color: #2e6b3a; }
.ps-flag { color: #a4262c; font-weight: 600; }

.ps-quote { color: #555; font-size: 0.9rem; border-left: 2px solid #d0d0d0; padding: 0 0 0 0.7rem; margin: 0.3rem 0 0.9rem; }
.ps-callout { border-left: 3px solid #1f4e79; background: #f5f7fa; padding: 0.6rem 0.9rem; margin: 0.4rem 0 0.9rem; color: #333; font-size: 0.92rem; }
.ps-callout.warn { border-left-color: #b7791f; background: #fbf7ef; }
.ps-callout.note { border-left-color: #999; background: #f7f7f7; font-size: 0.86rem; }

.ps-stats { color: #555; font-size: 0.9rem; margin: 0.2rem 0 0.8rem; }
.ps-stats b { color: #1d1d1f; }
.ps-legend { font-size: 0.8rem; color: #777; margin: 0 0 0.8rem; }
.ps-empty { color: #666; padding: 1.2rem 0; line-height: 1.7; }
.ps-footer { margin-top: 2.5rem; padding-top: 0.8rem; border-top: 1px solid #e3e3e3; color: #888; font-size: 0.8rem; }
</style>
"""

_REPO_URL = "https://github.com/Tushar700181/paper_summarizer"


def inject_css() -> None:
    """Call once, right after st.set_page_config."""
    st.markdown(_CSS, unsafe_allow_html=True)


def _e(text: object) -> str:
    return html.escape(str(text))


def hero(model_name: str) -> None:
    """Page header: title, one line on what the tool does, and a source link."""
    st.markdown(
        f"""
<div class="ps-header">
  <h1>Research Paper Summarizer</h1>
  <p>Summaries and answers drawn only from the paper, each with a page number and a quote that is
  checked against the PDF. <a href="{_REPO_URL}">Source</a></p>
</div>
""",
        unsafe_allow_html=True,
    )


PIPELINE_STEPS = [
    ("Validate the PDF", "type, size, password protection, and whether it has selectable text."),
    ("Extract text page by page", "so every citation can point back to a page."),
    ("Split pages into chunks", "with ids like p4-c2 (page 4, chunk 2)."),
    ("Retrieve with BM25", "the top chunks for Problem, Method, Key findings and Limitations separately."),
    ("Ask the model once", "for JSON: each finding has a claim, a chunk id and a verbatim quote."),
    ("Check every quote in Python", "against the cited chunk, other retrieved chunks, then the full page."),
]


def pipeline_strip() -> None:
    st.markdown(
        "\n".join(f"{i}. **{title}**: {detail}" for i, (title, detail) in enumerate(PIPELINE_STEPS, start=1))
    )


def panel_title(title: str, subtitle: str = "") -> None:
    sub = f'<div class="ps-panel-sub">{_e(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="ps-panel-title">{_e(title)}</div>{sub}', unsafe_allow_html=True)


# status keys: "exact" | "normalized" | "flagged"
_STATUS = {
    "exact": ('<span class="ps-ok">quote found</span>'),
    "normalized": ('<span class="ps-ok">quote found (spacing differs)</span>'),
    "flagged": ('<span class="ps-flag">quote not found in the paper</span>'),
}


def status_chip(status: str) -> str:
    return _STATUS.get(status, _STATUS["flagged"])


def section_header(name: str, summary: str, n_findings: int) -> None:
    st.markdown(
        f'<div class="ps-section-name">{_e(name)}</div><div class="ps-section-summary">{_e(summary)}</div>',
        unsafe_allow_html=True,
    )


def finding_card(statement: str, status: str, page: int | str, chunk_id: str) -> None:
    """One finding. Show the quote with quote_block right after calling this."""
    page_label = f"p. {_e(page)}" if page != "unknown" else "page unknown"
    st.markdown(
        f"""
<div class="ps-finding">{_e(statement)}
  <div class="meta">{page_label} · <code>{_e(chunk_id)}</code> · {status_chip(status)}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def quote_block(quote: str) -> None:
    st.markdown(f'<div class="ps-quote">“{_e(quote)}”</div>', unsafe_allow_html=True)


def callout(text: str, kind: str = "info", title: str = "") -> None:
    """kind: info | warn | note"""
    head = f"<b>{_e(title)}</b> " if title else ""
    st.markdown(f'<div class="ps-callout {kind}">{head}{_e(text)}</div>', unsafe_allow_html=True)


def stats_line(metrics: dict[str, int | str]) -> None:
    """One plain line of run numbers instead of a row of metric tiles."""
    parts = [f"<b>{_e(value)}</b> {_e(label.lower())}" for label, value in metrics.items()]
    st.markdown(f'<div class="ps-stats">{" · ".join(parts)}</div>', unsafe_allow_html=True)


def status_legend() -> None:
    st.markdown(
        '<div class="ps-legend">Each finding links to a page and chunk. "Quote found" means Python located '
        "the quoted words in the paper; a red note means it did not, so treat that finding with caution.</div>",
        unsafe_allow_html=True,
    )


def empty_state() -> None:
    st.markdown(
        """
<div class="ps-empty">
Choose a paper in the sidebar (upload a PDF or enter an arXiv ID), confirm it is public, and press
<b>Summarize</b>. <b>Compare both</b> runs the two prompts on the same evidence so you can see how they differ.
</div>
""",
        unsafe_allow_html=True,
    )


def footer(model_name: str = "") -> None:
    model = f"Model: {_e(model_name)}. " if model_name else ""
    st.markdown(
        f'<div class="ps-footer">{model}Summaries are generated by a language model and can miss or misstate '
        "findings. Check quotes and page numbers against the paper before citing it.</div>",
        unsafe_allow_html=True,
    )
