"""Visual layer for the Paper Summarizer: CSS, hero header and small HTML pieces.

Every function here only formats values it is given. Nothing is computed or invented.
"""

from __future__ import annotations

import html

import streamlit as st

INK = "#1B2430"
MUTED = "#5B6472"
ACCENT = "#0F5257"
PAPER = "#FAF8F4"
LINE = "#E2DBCC"

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"], .stMarkdown, .stText, p, li, label, input, textarea, button {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
h1, h2, h3, .ps-serif { font-family: 'Fraunces', Georgia, 'Times New Roman', serif !important; letter-spacing: -0.01em; }
.block-container { padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1320px; }
header[data-testid="stHeader"] { background: transparent; }

/* ---------- hero ---------- */
.ps-hero {
  position: relative; overflow: hidden;
  border-radius: 18px; padding: 34px 38px 28px;
  background:
    radial-gradient(1200px 300px at 85% -40%, rgba(15,82,87,0.20), transparent 60%),
    linear-gradient(135deg, #10343A 0%, #0F5257 55%, #2D6E6A 100%);
  color: #F6F1E7; box-shadow: 0 10px 30px rgba(16,52,58,0.18);
  margin-bottom: 1.4rem;
}
.ps-hero::after {
  content: ""; position: absolute; inset: 0; pointer-events: none;
  background-image: linear-gradient(rgba(255,255,255,0.05) 1px, transparent 1px),
                    linear-gradient(90deg, rgba(255,255,255,0.05) 1px, transparent 1px);
  background-size: 28px 28px; mask-image: linear-gradient(90deg, transparent 30%, #000 100%);
}
.ps-eyebrow { font-size: 0.75rem; letter-spacing: 0.16em; text-transform: uppercase; opacity: 0.75; font-weight: 600; }
.ps-title { font-family: 'Fraunces', Georgia, serif; font-size: 2.6rem; line-height: 1.1; margin: 8px 0 10px; font-weight: 600; color: #FFFDF8; }
.ps-tagline { font-size: 1.05rem; max-width: 760px; opacity: 0.92; line-height: 1.55; }
.ps-badges { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 18px; }
.ps-badge {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 5px 12px; border-radius: 999px; font-size: 0.8rem; font-weight: 500;
  background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.22); color: #FFFDF8;
}
.ps-badge b { font-weight: 600; opacity: 0.7; }

/* ---------- pipeline strip ---------- */
.ps-steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin: 6px 0 22px; }
.ps-step {
  background: #FFFFFF; border: 1px solid #E2DBCC; border-radius: 12px; padding: 12px 14px;
  position: relative;
}
.ps-step .n {
  width: 24px; height: 24px; border-radius: 50%; background: #0F5257; color: #fff;
  font-size: 0.75rem; font-weight: 600; display: inline-flex; align-items: center; justify-content: center;
}
.ps-step .t { font-weight: 600; font-size: 0.88rem; margin-top: 8px; color: #1B2430; }
.ps-step .d { font-size: 0.78rem; color: #5B6472; margin-top: 2px; line-height: 1.4; }
@media (max-width: 900px) { .ps-steps { grid-template-columns: repeat(2, 1fr); } }

/* ---------- panels & cards ---------- */
.ps-panel-title { font-family: 'Fraunces', Georgia, serif; font-size: 1.35rem; font-weight: 600; margin: 0 0 2px; color: #1B2430; }
.ps-panel-sub { color: #5B6472; font-size: 0.88rem; margin-bottom: 10px; }
.ps-section-head { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; }
.ps-section-name { font-family: 'Fraunces', Georgia, serif; font-size: 1.25rem; font-weight: 600; color: #1B2430; }
.ps-section-count { font-size: 0.78rem; color: #5B6472; }
.ps-section-summary { color: #2B3442; line-height: 1.6; margin: 6px 0 10px; }
.ps-finding {
  border-left: 3px solid #0F5257; background: #FBFAF7; border-radius: 0 10px 10px 0;
  padding: 10px 14px; margin: 8px 0 2px;
}
.ps-finding.flag { border-left-color: #B3261E; background: #FDF6F5; }
.ps-finding.norm { border-left-color: #7A8B8C; }
.ps-finding .text { color: #1B2430; line-height: 1.5; }
.ps-finding .meta { margin-top: 6px; display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
.ps-chip {
  display: inline-flex; align-items: center; gap: 5px; padding: 2px 9px; border-radius: 999px;
  font-size: 0.74rem; font-weight: 600; letter-spacing: 0.01em;
}
.ps-chip.ok   { background: #E3F1EC; color: #0E5A45; }
.ps-chip.norm { background: #ECEFF0; color: #3E4E50; }
.ps-chip.flag { background: #FBE4E1; color: #9C2018; }
.ps-chip.page { background: #F1ECE2; color: #5B4A2A; }
.ps-chip.chunk { background: transparent; color: #5B6472; border: 1px dashed #CFC6B3; font-family: ui-monospace, monospace; font-weight: 500; }

.ps-quote {
  font-family: 'Fraunces', Georgia, serif; font-style: italic; font-size: 1rem; color: #2B3442;
  border-left: 2px solid #CFC6B3; padding: 2px 0 2px 12px; margin: 4px 0 8px;
}
.ps-callout { border-radius: 12px; padding: 14px 16px; margin: 8px 0 14px; border: 1px solid; }
.ps-callout.info { background: #EEF5F5; border-color: #C9DEDF; color: #17474B; }
.ps-callout.warn { background: #FFF7E8; border-color: #F0DDB3; color: #6B4A0F; }
.ps-callout.note { background: #F6F3EC; border-color: #E2DBCC; color: #4A4335; font-size: 0.86rem; }
.ps-callout b { font-weight: 600; }

.ps-empty {
  border: 1.5px dashed #D6CDB9; border-radius: 16px; padding: 46px 30px; text-align: center; color: #5B6472;
  background: repeating-linear-gradient(45deg, #FBFAF6, #FBFAF6 12px, #F7F4EC 12px, #F7F4EC 24px);
}
.ps-empty .big { font-family: 'Fraunces', Georgia, serif; font-size: 1.4rem; color: #1B2430; margin-bottom: 6px; }

/* ---------- native widgets ---------- */
[data-testid="stMetric"] {
  background: #FFFFFF; border: 1px solid #E2DBCC; border-radius: 14px; padding: 14px 16px;
}
[data-testid="stMetricLabel"] p { font-size: 0.78rem !important; text-transform: uppercase; letter-spacing: 0.08em; color: #5B6472; }
[data-testid="stMetricValue"] { font-family: 'Fraunces', Georgia, serif; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid #E2DBCC; }
.stTabs [data-baseweb="tab"] { padding: 10px 16px; font-weight: 500; }
.stButton > button[kind="primary"], .stButton > button {
  border-radius: 10px; font-weight: 600; padding: 0.55rem 1.1rem;
}
.stButton > button[kind="primary"] { box-shadow: 0 4px 14px rgba(15,82,87,0.25); }
[data-testid="stExpander"] details { border-radius: 10px; }
[data-testid="stFileUploaderDropzone"] { border-radius: 12px; }
.ps-legend { display:flex; gap:14px; flex-wrap:wrap; font-size:0.8rem; color:#5B6472; margin: 2px 0 12px; }
.ps-footer { margin-top: 3rem; padding-top: 1rem; border-top: 1px solid #E2DBCC; color: #7A8290; font-size: 0.8rem; }
</style>
"""


def inject_css() -> None:
    """Call once, right after st.set_page_config."""
    st.markdown(_CSS, unsafe_allow_html=True)


def _e(text: object) -> str:
    return html.escape(str(text))


def hero(model_name: str, retrieval: str = "BM25", prompting: str = "Baseline · Chain of Thought") -> None:
    st.markdown(
        f"""
<div class="ps-hero">
  <div class="ps-eyebrow">Samsung Innovation Campus · Generative AI prototype</div>
  <div class="ps-title">AI Research Paper Summarizer</div>
  <div class="ps-tagline">Concise, page-referenced summaries of research papers. Every finding carries an
  exact quote, and every quote is checked against the PDF before you see it.</div>
  <div class="ps-badges">
    <span class="ps-badge"><b>Model</b> {_e(model_name)}</span>
    <span class="ps-badge"><b>Grounding</b> RAG · {_e(retrieval)}</span>
    <span class="ps-badge"><b>Prompting</b> {_e(prompting)}</span>
    <span class="ps-badge"><b>Guardrail</b> Source references + quote check</span>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


PIPELINE_STEPS = [
    ("Upload & validate", "PDF only, must contain selectable text"),
    ("Extract by page", "Text kept per page so citations stay exact"),
    ("Chunk", "Small chunks retain their source page and chunk id"),
    ("Retrieve (BM25)", "Top chunks per section: Problem, Method, Findings, Limits"),
    ("Generate", "Gemini returns JSON: finding + chunk id + exact quote"),
    ("Verify", "Python checks each quote exists in the paper"),
]


def pipeline_strip() -> None:
    cells = "".join(
        f'<div class="ps-step"><span class="n">{i}</span><div class="t">{_e(t)}</div><div class="d">{_e(d)}</div></div>'
        for i, (t, d) in enumerate(PIPELINE_STEPS, start=1)
    )
    st.markdown(f'<div class="ps-steps">{cells}</div>', unsafe_allow_html=True)


def panel_title(title: str, subtitle: str = "") -> None:
    sub = f'<div class="ps-panel-sub">{_e(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="ps-panel-title">{_e(title)}</div>{sub}', unsafe_allow_html=True)


# status keys: "exact" | "normalized" | "flagged"
_STATUS = {
    "exact": ("ok", "✓ Verified", ""),
    "normalized": ("norm", "✓ Verified · formatting", "norm"),
    "flagged": ("flag", "⚠ Not found in source", "flag"),
}


def status_chip(status: str) -> str:
    cls, label, _ = _STATUS.get(status, _STATUS["flagged"])
    return f'<span class="ps-chip {cls}">{label}</span>'


def section_header(name: str, summary: str, n_findings: int) -> None:
    st.markdown(
        f"""
<div class="ps-section-head"><span class="ps-section-name">{_e(name)}</span>
<span class="ps-section-count">{n_findings} finding{'s' if n_findings != 1 else ''}</span></div>
<div class="ps-section-summary">{_e(summary)}</div>
""",
        unsafe_allow_html=True,
    )


def finding_card(statement: str, status: str, page: int | str, chunk_id: str) -> None:
    """Card for one finding. Put the quote in an st.expander right after calling this."""
    extra = _STATUS.get(status, _STATUS["flagged"])[2]
    st.markdown(
        f"""
<div class="ps-finding {extra}">
  <div class="text">{_e(statement)}</div>
  <div class="meta">{status_chip(status)}<span class="ps-chip page">Page {_e(page)}</span>
  <span class="ps-chip chunk">{_e(chunk_id)}</span></div>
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


def status_legend() -> None:
    st.markdown(
        '<div class="ps-legend">'
        f'<span>{status_chip("exact")} exact quote found</span>'
        f'<span>{status_chip("normalized")} same words, PDF spacing differs</span>'
        f'<span>{status_chip("flagged")} quote not found, treat with caution</span>'
        "</div>",
        unsafe_allow_html=True,
    )


def empty_state() -> None:
    st.markdown(
        """
<div class="ps-empty">
  <div class="big">Your summary will appear here</div>
  Upload a text-based PDF, pick a prompt, confirm the paper is public, then press <b>Summarize</b>.<br/>
  Try <b>Compare both</b> to see Baseline and Chain of Thought side by side.
</div>
""",
        unsafe_allow_html=True,
    )


def footer() -> None:
    st.markdown(
        '<div class="ps-footer">AI-generated summaries can miss or misstate findings. '
        "Check quotes and page numbers against the paper before citing it.</div>",
        unsafe_allow_html=True,
    )
