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
HIGHLIGHT = "#FFE15A"
REPO_URL = "https://github.com/Tushar700181/paper_summarizer"

_CSS = """
<style>
/* VOICE  everyday tool for students and researchers, confident but calm
   IDEA   a reader's marked-up copy of a paper: highlighter, margin page numbers, proof marks
   PICTURE the annotated page in the masthead; in results, the page map of what was cited
   COLOUR ultramarine field (sidebar), white paper, ink, highlighter yellow accent, red for problems
   TYPE   Spectral (display + reading text) and Inter (interface)
   LAYOUT blue control column left; title + illustration across the top; article below */
@import url('https://fonts.googleapis.com/css2?family=Spectral:ital,wght@0,400;0,500;0,600;1,400&family=Inter:wght@400;500;600;700&display=swap');

:root { --ink: #14110F; --muted: #5B5F6E; --rule: #E2E4EC; --ultra: #1D2BD8; --deep: #1622A8; --wash: #EEF0FF; --hl: #FFE15A; --red: #B42318; }
html, body, [class*="css"], p, li, label, input, textarea, button, .stMarkdown { font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1080px; }
header[data-testid="stHeader"] { background: transparent; }
h1, h2, h3, h4, h5 { font-family: 'Spectral', Georgia, serif !important; font-weight: 500 !important; letter-spacing: -0.01em; color: var(--ink); }

/* ---- sidebar: the blue control column ---- */
[data-testid="stSidebar"] { background: var(--ultra); }
[data-testid="stSidebar"] > div { background: var(--ultra); }
[data-testid="stSidebar"] h3 { color: #fff; font-size: 1.6rem; margin: 0 0 0.1rem; }
[data-testid="stSidebar"] label, [data-testid="stSidebar"] label p, [data-testid="stSidebar"] .stMarkdown p, [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { color: #fff !important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"], [data-testid="stSidebar"] [data-testid="stCaptionContainer"] *, [data-testid="stSidebar"] small { color: rgba(255,255,255,0.88) !important; opacity: 1 !important; }
[data-testid="stSidebar"] [data-baseweb="input"], [data-testid="stSidebar"] [data-baseweb="textarea"], [data-testid="stSidebar"] [data-baseweb="select"] > div { background: #fff !important; border-color: #fff !important; border-radius: 4px; }
[data-testid="stSidebar"] input, [data-testid="stSidebar"] textarea, [data-testid="stSidebar"] [data-baseweb="select"] * { color: var(--ink) !important; -webkit-text-fill-color: var(--ink); }
[data-testid="stSidebar"] input::placeholder, [data-testid="stSidebar"] textarea::placeholder { color: #7A7E8C !important; -webkit-text-fill-color: #7A7E8C; }
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] { background: rgba(255,255,255,0.08); border: 1px dashed rgba(255,255,255,0.6); border-radius: 4px; }
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * { color: #fff; }
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button { background: #fff; border: none; }
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button * { color: var(--ink) !important; }
[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] * { color: #fff !important; }
[data-testid="stSidebar"] [role="tablist"] { border-bottom: 1px solid rgba(255,255,255,0.3); }
[data-testid="stSidebar"] [data-testid="stTab"] p { color: rgba(255,255,255,0.72) !important; }
[data-testid="stSidebar"] [data-testid="stTab"][aria-selected="true"] p { color: #fff !important; font-weight: 600; }
[data-testid="stSidebar"] .react-aria-SelectionIndicator { background: var(--hl) !important; }
[data-testid="stSidebar"] button[kind="primary"] { background: var(--hl); color: var(--ink); border: none; font-weight: 600; }
[data-testid="stSidebar"] button[kind="primary"]:hover { background: #FFEB8A; color: var(--ink); }
[data-testid="stSidebar"] button[kind="primary"] p { color: var(--ink) !important; }
[data-testid="stSidebar"] button[kind="secondary"] { background: transparent; border: 1px solid rgba(255,255,255,0.7); }
[data-testid="stSidebar"] button[kind="secondary"] p { color: #fff !important; }
[data-testid="stSidebar"] button[kind="secondary"]:hover { border-color: #fff; background: rgba(255,255,255,0.08); }
[data-testid="stSidebar"] button:disabled { opacity: 0.45; }
[data-testid="stSidebar"] [data-testid="stCheckbox"] label span:first-child { background-color: #fff !important; border-color: #fff !important; }
[data-testid="stSidebar"] [data-testid="stCheckbox"] label span:first-child svg, [data-testid="stSidebar"] [data-testid="stCheckbox"] label span:first-child path { fill: var(--ultra) !important; color: var(--ultra) !important; }
[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] * , [data-testid="stSidebarHeader"] * { color: #fff; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.25); }

/* ---- masthead ---- */
.ps-mast { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 400px); gap: 1.5rem; align-items: end; border-bottom: 2px solid var(--ink); padding-bottom: 1.1rem; margin-bottom: 0.4rem; }
.ps-mast h1 { font-size: clamp(2.3rem, 4.6vw, 3.4rem); line-height: 1.02; letter-spacing: -0.02em; margin: 0; padding: 0; }
.ps-mast p { margin: 0.9rem 0 0; color: #2A2623; font-family: 'Spectral', Georgia, serif; font-size: 1.2rem; line-height: 1.5; max-width: 30rem; }
.ps-mast-meta { margin-top: 1rem; font-size: 0.85rem; color: var(--muted); }
.ps-mast-meta a { color: var(--ultra); text-decoration: none; font-weight: 600; }
.ps-mast.compact { grid-template-columns: minmax(0, 1fr); padding-bottom: 0.8rem; }
.ps-mast.compact h1 { font-size: 1.9rem; }
.ps-mast.compact p { font-size: 1.05rem; margin-top: 0.4rem; }
.ps-mast svg { width: 100%; height: auto; display: block; }
@media (max-width: 760px) { .ps-mast { grid-template-columns: minmax(0, 1fr); } .ps-mast-art { max-width: 340px; } }

/* ---- tabs ---- */
[data-testid="stTab"] p { font-size: 0.98rem; font-weight: 500; }
[data-testid="stTab"][aria-selected="true"] p { font-weight: 600; }

/* ---- sections set like an article ---- */
.ps-section { margin: 2.6rem 0 0.4rem; display: flex; align-items: baseline; gap: 0.8rem; }
.ps-section-name { font-family: 'Spectral', Georgia, serif; font-weight: 500; font-size: 2rem; line-height: 1.1; color: var(--ink); }
.ps-section-count { font-size: 0.85rem; color: var(--muted); }
.ps-section-summary { font-family: 'Spectral', Georgia, serif; font-size: 1.2rem; line-height: 1.6; color: #2A2623; margin: 0.4rem 0 0.9rem; max-width: 46rem; }

/* ---- a finding hangs off its page number in the margin ---- */
.ps-finding { display: grid; grid-template-columns: 4.4rem minmax(0, 1fr); gap: 0 1.1rem; padding: 1rem 0; border-top: 1px solid var(--rule); }
.ps-margin { text-align: right; }
.ps-page { font-family: 'Spectral', Georgia, serif; font-size: 1.6rem; line-height: 1; color: var(--ultra); white-space: nowrap; }
.ps-page small { display: block; font-family: 'Inter', sans-serif; font-size: 0.72rem; color: var(--muted); margin-top: 0.3rem; }
.ps-claim { font-weight: 600; color: var(--ink); line-height: 1.45; }
.ps-quote { font-family: 'Spectral', Georgia, serif; font-size: 1.08rem; line-height: 1.7; color: #2A2623; margin-top: 0.35rem; }
.ps-quote mark { background: linear-gradient(104deg, rgba(255,225,90,0) 0.4%, var(--hl) 1.6%, rgba(255,225,90,0.85) 96%, rgba(255,225,90,0) 99%); color: inherit; padding: 0.05em 0.15em; box-decoration-break: clone; -webkit-box-decoration-break: clone; }
.ps-quote.flag mark { background: none; text-decoration: underline wavy var(--red); text-decoration-thickness: 1.5px; text-underline-offset: 5px; }
.ps-check { font-size: 0.8rem; color: var(--muted); margin-top: 0.4rem; }
.ps-check b { font-weight: 600; color: var(--ultra); }
.ps-check.flag b { color: var(--red); }

/* ---- run figures ---- */
.ps-ledger { display: grid; grid-template-columns: repeat(auto-fit, minmax(7.5rem, 1fr)); border-top: 2px solid var(--ink); border-bottom: 1px solid var(--rule); margin: 0.8rem 0 1.4rem; }
.ps-ledger div { padding: 0.8rem 0.9rem 0.8rem 0; }
.ps-ledger div + div { border-left: 1px solid var(--rule); padding-left: 0.9rem; }
.ps-ledger b { display: block; font-family: 'Spectral', Georgia, serif; font-weight: 500; font-size: 2.3rem; line-height: 1.05; color: var(--ink); white-space: nowrap; }
.ps-ledger b.flag { color: var(--red); }
.ps-ledger span { font-size: 0.82rem; color: var(--muted); }

/* ---- page map: a thumbnail per PDF page ---- */
.ps-map-title { font-family: 'Spectral', Georgia, serif; font-size: 1.4rem; margin: 0.2rem 0 0.7rem; color: var(--ink); }
.ps-map { display: flex; flex-wrap: wrap; gap: 8px 6px; }
.ps-thumb { width: 38px; }
.ps-sheet { position: relative; height: 50px; background: #fff repeating-linear-gradient(#fff 0 5px, #E6E8EF 5px 6px) 4px 8px / calc(100% - 8px) calc(100% - 12px) no-repeat; border: 1px solid #C9CCD8; border-radius: 2px; display: flex; flex-direction: column; justify-content: center; gap: 3px; padding: 0 4px; }
.ps-sheet.used { border-color: var(--ink); box-shadow: 2px 2px 0 var(--ink); }
.ps-sheet i { display: block; height: 5px; border-radius: 1px; background: var(--hl); }
.ps-sheet i.bad { background: var(--red); }
.ps-thumb span { display: block; text-align: center; font-size: 0.7rem; color: var(--muted); margin-top: 3px; }
.ps-map-key { font-size: 0.82rem; color: var(--muted); margin: 0.6rem 0 0.4rem; }
.ps-map-key i { display: inline-block; width: 14px; height: 6px; margin: 0 0.35rem 0 0.9rem; vertical-align: 2px; }

/* ---- notes, panels ---- */
.ps-callout { border-left: 3px solid var(--ultra); padding: 0.55rem 0.95rem; margin: 0.6rem 0 1rem; color: #2A2623; font-size: 0.93rem; background: var(--wash); }
.ps-callout.warn { border-left-color: #B7791F; background: #FBF5E6; }
.ps-callout.note { border-left-color: var(--muted); background: transparent; color: var(--muted); font-size: 0.86rem; }
.ps-panel-title { font-family: 'Spectral', Georgia, serif; font-size: 2rem; color: var(--ink); margin-top: 1.2rem; line-height: 1.1; }
.ps-panel-sub { color: var(--muted); font-size: 0.95rem; margin: 0.3rem 0 1rem; }
.ps-legend { font-size: 0.86rem; color: var(--muted); margin: 0.2rem 0 0.4rem; }
.ps-legend mark { background: var(--hl); color: var(--ink); padding: 0 0.15em; }
.ps-legend u { text-decoration: underline wavy var(--red); text-underline-offset: 3px; color: var(--ink); }

/* ---- empty state ---- */
.ps-empty h3 { font-size: 2rem; margin: 1.8rem 0 0.3rem; }
.ps-empty p { font-family: 'Spectral', Georgia, serif; font-size: 1.2rem; line-height: 1.6; color: #2A2623; max-width: 42rem; margin-bottom: 1.1rem; }
[class*="st-key-example_"] button { min-height: 150px; align-items: flex-start; justify-content: flex-start; text-align: left; padding: 1rem 1.1rem; background: #fff; border: 1px solid var(--ink); border-radius: 3px; box-shadow: 4px 4px 0 var(--ink); transition: transform 0.12s ease, box-shadow 0.12s ease; }
[class*="st-key-example_"] button:hover { transform: translate(-2px, -2px); box-shadow: 6px 6px 0 var(--ultra); border-color: var(--ultra); color: var(--ink); }
[class*="st-key-example_"] button:active { transform: translate(2px, 2px); box-shadow: 1px 1px 0 var(--ink); }
[class*="st-key-example_"] button > div, [class*="st-key-example_"] button [data-testid="stMarkdownContainer"] { width: 100%; justify-content: flex-start; text-align: left; }
[class*="st-key-example_"] button p { text-align: left; font-size: 0.85rem; color: var(--muted); line-height: 1.45; margin: 0; }
[class*="st-key-example_"] button strong { display: block; font-family: 'Spectral', Georgia, serif; font-weight: 500; font-size: 1.35rem; line-height: 1.15; color: var(--ink); margin-bottom: 0.5rem; }
[class*="st-key-example_"] button em { display: block; font-style: normal; color: var(--ultra); font-weight: 600; margin-top: 0.6rem; }
@media (prefers-reduced-motion: reduce) { [class*="st-key-example_"] button { transition: none; } }

.ps-footer { margin-top: 3.5rem; padding-top: 0.8rem; border-top: 1px solid var(--rule); color: var(--muted); font-size: 0.8rem; }
.ps-footer a { color: var(--ultra); }
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button { border-radius: 4px; font-weight: 600; }
.stFormSubmitButton > button[kind="primaryFormSubmit"], .stFormSubmitButton > button { padding-inline: 1.4rem; }
[data-testid="stExpander"] details { border-radius: 4px; border-color: var(--rule); }
[data-testid="stExpander"] summary p { font-size: 0.88rem; color: var(--muted); }
.stTextInput [data-baseweb="input"] { border-radius: 4px; }
</style>
"""


def inject_css() -> None:
    """Call once, right after st.set_page_config."""
    st.markdown(_CSS, unsafe_allow_html=True)


def _e(text: object) -> str:
    return html.escape(str(text))


def _annotated_page_svg() -> str:
    """The masthead picture: a page of a paper with highlighted lines pulled out as margin notes."""
    ink, ultra, hl, red, line = INK, ACCENT, HIGHLIGHT, RED, "#C9CCD8"
    seed = 7
    parts = [
        # back sheet, paler and turned
        f'<g transform="rotate(5 205 140)"><rect x="118" y="22" width="178" height="236" fill="#E3E6FA" stroke="{line}"/></g>',
        # front sheet with a hard offset shadow
        f'<rect x="96" y="20" width="182" height="236" fill="{ink}" transform="translate(5 5)"/>',
        f'<rect x="96" y="20" width="182" height="236" fill="#fff" stroke="{ink}" stroke-width="1.5"/>',
        f'<rect x="112" y="36" width="128" height="9" fill="{ink}"/>',
        '<rect x="112" y="50" width="86" height="5" fill="#9095A8"/>',
    ]
    highlights = {(0, 2): "ok", (1, 3): "ok", (0, 11): "ok", (1, 13): "bad"}
    for col, x in enumerate((112, 190)):
        for row in range(16):
            y = 70 + row * 11
            seed = seed * 16807 % 2147483647
            width = 58 + seed % 16 if row % 6 != 5 else 30 + seed % 20
            mark = highlights.get((col, row))
            if mark == "ok":
                parts.append(f'<rect x="{x - 2}" y="{y - 4}" width="{width + 4}" height="8" fill="{hl}"/>')
            parts.append(f'<rect x="{x}" y="{y - 1.5}" width="{width}" height="3" fill="{line if not mark else ink}"/>')
            if mark == "bad":
                wave = " ".join(f"q 2 {'-' if i % 2 else ''}2.4 4 0" for i in range(width // 4))
                parts.append(f'<path d="M {x} {y + 4} {wave}" fill="none" stroke="{red}" stroke-width="1.2"/>')
    notes = [
        (2, 0, "Problem", "p. 1", ultra),
        (3, 1, "Method", "p. 4", ultra),
        (11, 0, "Key finding", "p. 6", ultra),
        (13, 1, "Not found", "check", red),
    ]
    for i, (row, col, label, page, colour) in enumerate(notes):
        y = 70 + row * 11
        start_x = 112 + 60 if col == 0 else 190 + 62
        ny = 44 + i * 58
        parts.append(
            f'<path d="M {start_x} {y} C 300 {y}, 290 {ny + 8}, 318 {ny + 8}" fill="none" stroke="{colour}" stroke-width="1.3"/>'
            f'<circle cx="{start_x}" cy="{y}" r="2.6" fill="{colour}"/>'
            f'<text x="324" y="{ny + 6}" font-family="Spectral, Georgia, serif" font-size="17" fill="{colour}">{label}</text>'
            f'<text x="324" y="{ny + 24}" font-family="Inter, sans-serif" font-size="11.5" fill="#5B5F6E">{page}</text>'
        )
    return (
        '<svg viewBox="80 10 340 262" role="img" aria-label="A page of a paper with highlighted sentences '
        'linked to margin notes for problem, method and key finding, and one sentence flagged as not found">'
        + "".join(parts) + "</svg>"
    )


def hero(model_name: str, compact: bool = False) -> None:
    """Masthead: title and promise on the left, the annotated page on the right.

    `compact` drops the picture once there are results, so they start higher up.
    """
    art = "" if compact else f'<div class="ps-mast-art">{_annotated_page_svg()}</div>'
    st.markdown(
        f"""
<div class="ps-mast{' compact' if compact else ''}">
  <div>
    <h1>Research Paper Summarizer</h1>
    <p>Get the problem, method, findings and limits of any paper, with every claim pinned to a quote on its page.</p>
    <div class="ps-mast-meta">Running {_e(model_name)}. <a href="{REPO_URL}">Source on GitHub</a></div>
  </div>
  {art}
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
    """A thumbnail per PDF page with a highlight bar per quoted finding (yellow found, red not found).

    `cited` maps page number -> (found count, not-found count).
    """
    if total_pages <= 0:
        return
    used = sum(1 for ok, bad in cited.values() if ok or bad)
    thumbs = []
    for number in range(1, total_pages + 1):
        ok, bad = cited.get(number, (0, 0))
        bars = '<i></i>' * min(ok, 6) + '<i class="bad"></i>' * min(bad, 6)
        cls = "ps-sheet used" if ok or bad else "ps-sheet"
        thumbs.append(
            f'<div class="ps-thumb" title="Page {number}: {ok} found, {bad} not found">'
            f'<div class="{cls}">{bars}</div><span>{number}</span></div>'
        )
    pages_word = "page" if used == 1 else "pages"
    st.markdown(
        f'<div class="ps-map-title">The summary draws on {used} {pages_word} of {total_pages}</div>'
        f'<div class="ps-map">{"".join(thumbs)}</div>'
        f'<div class="ps-map-key">Each bar is one quoted finding.'
        f'<i style="background:{HIGHLIGHT}"></i>quote found on that page'
        f'<i style="background:{RED}"></i>not found</div>',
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
<p>Pick a classic below, or upload a PDF or enter an arXiv ID in the blue panel. You get a four-part
summary where every claim carries a quote and a page number, checked against the PDF, and then you
can ask the paper your own questions.</p>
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
