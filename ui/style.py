"""Presentation helpers: stylesheet and small HTML pieces.

Every function here only formats values it is given; nothing is computed or invented.

Design idea: a reader's annotated copy of a paper. Summaries are set like a journal
article (Spectral for reading text, Inter for interface), each finding hangs off its
page number in the margin, verified quotes are marked as if with a highlighter, and a
quote the checker could not find gets a red wavy underline, like a proofreader's query.
Colours: white paper, near-black ink, one ultramarine accent, red only for problems.
"""

from __future__ import annotations

import html

import streamlit as st

INK = "#14110F"
ACCENT = "#1D2BD8"
RED = "#B42318"
REPO_URL = "https://github.com/Tushar700181/paper_summarizer"

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Spectral:ital,wght@0,400;0,500;0,600;1,400&family=Inter:wght@400;500;600&display=swap');

:root { --ink: #14110F; --muted: #5E6270; --rule: #E3E5EC; --accent: #1D2BD8; --wash: #E4E8FF; --red: #B42318; --side: #F4F5F9; }
html, body, [class*="css"], p, li, label, input, textarea, button, .stMarkdown { font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }
.block-container { padding-top: 0; padding-bottom: 3rem; max-width: 1040px; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] { background: var(--side); border-right: 1px solid var(--rule); }
[data-testid="stSidebar"] h3 { font-family: 'Spectral', Georgia, serif; font-weight: 500; font-size: 1.35rem; margin-bottom: 0.2rem; }
h1, h2, h3, h4 { font-family: 'Spectral', Georgia, serif !important; font-weight: 500 !important; letter-spacing: -0.01em; color: var(--ink); }

/* masthead: a journal running head with a heavy-thin double rule */
.ps-mast { border-top: 6px solid var(--accent); padding-top: 1.6rem; margin-bottom: 1.2rem; }
.ps-mast-row { display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between; gap: 0.6rem 2rem; }
.ps-mast h1 { font-size: clamp(2rem, 4vw, 2.7rem); line-height: 1.05; letter-spacing: -0.02em; margin: 0; padding: 0; }
.ps-mast p { margin: 0.5rem 0 0; color: var(--muted); font-size: 1rem; max-width: 40rem; }
.ps-mast-side { font-size: 0.85rem; color: var(--muted); text-align: right; line-height: 1.5; }
.ps-mast-side a { color: var(--accent); text-decoration: none; font-weight: 500; }
.ps-mast-rule { margin-top: 1.1rem; border-top: 2px solid var(--ink); border-bottom: 1px solid var(--ink); height: 4px; }

/* sections set like an article */
.ps-section { margin: 2.2rem 0 0.4rem; }
.ps-section-name { font-family: 'Spectral', Georgia, serif; font-weight: 500; font-size: 1.75rem; line-height: 1.1; color: var(--ink); }
.ps-section-count { font-size: 0.85rem; color: var(--muted); margin-left: 0.6rem; font-family: 'Inter', sans-serif; }
.ps-section-summary { font-family: 'Spectral', Georgia, serif; font-size: 1.15rem; line-height: 1.6; color: #2A2623; margin: 0.5rem 0 0.8rem; max-width: 44rem; }

/* a finding hangs off its page number in the margin */
.ps-finding { display: grid; grid-template-columns: 4.2rem minmax(0, 1fr); gap: 0 1rem; padding: 0.9rem 0; border-top: 1px solid var(--rule); }
.ps-margin { text-align: right; padding-top: 0.1rem; }
.ps-page { font-family: 'Spectral', Georgia, serif; font-size: 1.5rem; line-height: 1; color: var(--accent); white-space: nowrap; }
.ps-page small { display: block; font-family: 'Inter', sans-serif; font-size: 0.72rem; color: var(--muted); margin-top: 0.25rem; }
.ps-claim { font-weight: 500; color: var(--ink); line-height: 1.45; }
.ps-quote { font-family: 'Spectral', Georgia, serif; font-size: 1.05rem; line-height: 1.6; color: #2A2623; margin-top: 0.35rem; }
.ps-quote mark { background: linear-gradient(transparent 52%, var(--wash) 52%); color: inherit; padding: 0 0.1em; }
.ps-quote.flag mark { background: none; text-decoration: underline wavy var(--red); text-decoration-thickness: 1.5px; text-underline-offset: 4px; }
.ps-check { font-size: 0.8rem; color: var(--muted); margin-top: 0.35rem; }
.ps-check b { font-weight: 600; color: var(--accent); }
.ps-check.flag b { color: var(--red); }

/* run figures as a ledger row */
.ps-ledger { display: grid; grid-template-columns: repeat(auto-fit, minmax(7.5rem, 1fr)); border-top: 1px solid var(--ink); border-bottom: 1px solid var(--rule); margin: 0.6rem 0 1.2rem; }
.ps-ledger div { padding: 0.7rem 0.9rem 0.7rem 0; }
.ps-ledger div + div { border-left: 1px solid var(--rule); padding-left: 0.9rem; }
.ps-ledger b { display: block; font-family: 'Spectral', Georgia, serif; font-weight: 500; font-size: 1.9rem; line-height: 1.1; color: var(--ink); white-space: nowrap; }
.ps-ledger b.flag { color: var(--red); }
.ps-ledger span { font-size: 0.82rem; color: var(--muted); }

/* where the evidence came from: one column per PDF page */
.ps-strip-title { font-family: 'Spectral', Georgia, serif; font-size: 1.25rem; margin: 0.4rem 0 0.6rem; color: var(--ink); }
.ps-strip { display: flex; align-items: stretch; gap: 3px; height: 84px; border-bottom: 1px solid var(--ink); }
.ps-strip .pg { flex: 1 1 0; display: flex; flex-direction: column-reverse; gap: 2px; background: linear-gradient(var(--side), var(--side)) bottom / 100% 8px no-repeat; }
.ps-strip .ok { background: var(--accent); border-radius: 1px; }
.ps-strip .bad { background: var(--red); border-radius: 1px; }
.ps-strip-axis { display: flex; justify-content: space-between; font-size: 0.75rem; color: var(--muted); margin: 0.25rem 0 0.2rem; }
.ps-strip-key { font-size: 0.8rem; color: var(--muted); margin-bottom: 0.6rem; }
.ps-strip-key i { display: inline-block; width: 10px; height: 10px; margin: 0 0.3rem 0 0.8rem; vertical-align: -1px; }

.ps-callout { border-left: 3px solid var(--accent); padding: 0.5rem 0.9rem; margin: 0.6rem 0 1rem; color: #2A2623; font-size: 0.93rem; background: #F7F8FC; }
.ps-callout.warn { border-left-color: #B7791F; background: #FBF7EE; }
.ps-callout.note { border-left-color: var(--muted); background: transparent; color: var(--muted); font-size: 0.86rem; }
.ps-panel-title { font-family: 'Spectral', Georgia, serif; font-size: 1.6rem; color: var(--ink); margin-top: 0.8rem; }
.ps-panel-sub { color: var(--muted); font-size: 0.92rem; margin-bottom: 0.8rem; }
.ps-legend { font-size: 0.85rem; color: var(--muted); margin: 0 0 0.4rem; }
.ps-legend mark { background: linear-gradient(transparent 52%, var(--wash) 52%); color: var(--ink); }
.ps-legend u { text-decoration: underline wavy var(--red); text-underline-offset: 3px; color: var(--ink); }

.ps-empty h3 { font-size: 1.75rem; margin: 1.6rem 0 0.4rem; }
.ps-empty p { font-family: 'Spectral', Georgia, serif; font-size: 1.15rem; line-height: 1.6; color: #2A2623; max-width: 40rem; }
.ps-footer { margin-top: 3rem; padding-top: 0.8rem; border-top: 1px solid var(--rule); color: var(--muted); font-size: 0.8rem; }
.ps-footer a { color: var(--accent); }

.stTabs [data-baseweb="tab-list"] { gap: 1.4rem; border-bottom: 1px solid var(--rule); }
.stTabs [data-baseweb="tab"] { padding: 0.6rem 0; font-weight: 500; }
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button { border-radius: 4px; font-weight: 500; }
[data-testid="stExpander"] details { border-radius: 4px; border-color: var(--rule); }
</style>
"""


def inject_css() -> None:
    """Call once, right after st.set_page_config."""
    st.markdown(_CSS, unsafe_allow_html=True)


def _e(text: object) -> str:
    return html.escape(str(text))


def hero(model_name: str) -> None:
    """Masthead: title, what the tool does, and the model and source on the right."""
    st.markdown(
        f"""
<div class="ps-mast">
  <div class="ps-mast-row">
    <div>
      <h1>Research Paper Summarizer</h1>
      <p>Read a paper in five minutes, and know where every sentence of the summary came from.</p>
    </div>
    <div class="ps-mast-side">Model {_e(model_name)}<br/><a href="{REPO_URL}">Source on GitHub</a></div>
  </div>
  <div class="ps-mast-rule"></div>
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


def section_header(name: str, summary: str, n_findings: int) -> None:
    count = f"{n_findings} finding{'s' if n_findings != 1 else ''}" if n_findings else "no quoted findings"
    st.markdown(
        f'<div class="ps-section"><span class="ps-section-name">{_e(name)}</span>'
        f'<span class="ps-section-count">{count}</span></div>'
        f'<div class="ps-section-summary">{_e(summary)}</div>',
        unsafe_allow_html=True,
    )


_CHECK_TEXT = {
    "exact": "Quote found word for word.",
    "normalized": "Quote found (PDF spacing differs).",
    "flagged": "Quote not found in the paper. Check before using.",
}


def finding(statement: str, quote: str, status: str, page: int | str, chunk_id: str, note: str = "") -> None:
    """One finding: page number in the margin, claim, highlighted quote, check result."""
    flag = " flag" if status == "flagged" else ""
    page_html = f"p.&nbsp;{_e(page)}" if page != "unknown" else "p.&nbsp;?"
    extra = f" {_e(note)}" if note else ""
    st.markdown(
        f"""
<div class="ps-finding">
  <div class="ps-margin"><div class="ps-page">{page_html}<small>{_e(chunk_id)}</small></div></div>
  <div>
    <div class="ps-claim">{_e(statement)}</div>
    <div class="ps-quote{flag}">“<mark>{_e(quote)}</mark>”</div>
    <div class="ps-check{flag}"><b>{_CHECK_TEXT.get(status, _CHECK_TEXT["flagged"])}</b>{extra}</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


def reading_text(text: str) -> None:
    """A paragraph set in the reading face, for summaries and answers."""
    st.markdown(f'<div class="ps-section-summary">{_e(text)}</div>', unsafe_allow_html=True)


def callout(text: str, kind: str = "info", title: str = "") -> None:
    """kind: info | warn | note"""
    head = f"<b>{_e(title)}</b> " if title else ""
    st.markdown(f'<div class="ps-callout {kind}">{head}{_e(text)}</div>', unsafe_allow_html=True)


def ledger(metrics: dict[str, int | str], flagged_key: str = "Flagged") -> None:
    """Run figures as a row of large numbers with plain labels."""
    cells = "".join(
        f'<div><b class="{"flag" if label == flagged_key and str(value) not in {"0", "—"} else ""}">{_e(value)}</b>'
        f"<span>{_e(label)}</span></div>"
        for label, value in metrics.items()
    )
    st.markdown(f'<div class="ps-ledger">{cells}</div>', unsafe_allow_html=True)


def page_strip(total_pages: int, cited: dict[int, tuple[int, int]]) -> None:
    """One column per PDF page with a mark per quoted finding: blue found, red not found.

    `cited` maps page number -> (found count, not-found count).
    """
    if total_pages <= 0:
        return
    used = sum(1 for ok, bad in cited.values() if ok or bad)
    tallest = max((ok + bad for ok, bad in cited.values()), default=0)
    unit = 100 / max(4, tallest)
    cols = []
    for number in range(1, total_pages + 1):
        ok, bad = cited.get(number, (0, 0))
        marks = "".join(
            f'<span class="{cls}" style="height:calc({unit:.1f}% - 2px)"></span>'
            for cls, count in (("ok", ok), ("bad", bad))
            for _ in range(count)
        )
        cols.append(f'<div class="pg" title="Page {number}: {ok} found, {bad} not found">{marks}</div>')
    pages_word = "page" if used == 1 else "pages"
    st.markdown(
        f'<div class="ps-strip-title">The summary draws on {used} {pages_word} of {total_pages}</div>'
        f'<div class="ps-strip">{"".join(cols)}</div>'
        f'<div class="ps-strip-axis"><span>p. 1</span><span>p. {total_pages}</span></div>'
        f'<div class="ps-strip-key">Each mark is one quoted finding.'
        f'<i style="background:{ACCENT}"></i>quote found<i style="background:{RED}"></i>not found</div>',
        unsafe_allow_html=True,
    )


def status_legend() -> None:
    st.markdown(
        '<div class="ps-legend">Quotes are copied from the paper by the model, then looked up in the PDF by Python. '
        "<mark>Highlighted</mark> quotes were found; <u>underlined in red</u> ones were not.</div>",
        unsafe_allow_html=True,
    )


def empty_state() -> None:
    st.markdown(
        """
<div class="ps-empty">
<h3>Start with a paper</h3>
<p>Upload a PDF or enter an arXiv ID in the sidebar, or try one of the papers below. You get the problem,
method, key findings and limitations, each backed by a quote you can find on the page it cites.
Then ask the paper your own questions.</p>
</div>
""",
        unsafe_allow_html=True,
    )


def footer(model_name: str = "") -> None:
    st.markdown(
        '<div class="ps-footer">Summaries are written by a language model and can miss or misstate findings. '
        f'Check quotes and page numbers against the paper before citing it. <a href="{REPO_URL}">Source</a></div>',
        unsafe_allow_html=True,
    )
