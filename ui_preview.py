"""Design preview with SAMPLE data. Not part of the real app.

Run: streamlit run ui_preview.py
Shows the layout app.py should follow, using values copied from one real CoT run.
"""

import streamlit as st

from ui import style
from ui.explain import render_how_it_works, render_safety

st.set_page_config(page_title="AI Research Paper Summarizer", page_icon="📄", layout="wide")
style.inject_css()
style.hero(model_name="gemini-3.5-flash-lite")

SAMPLE = {
    "Problem": (
        "The paper addresses expanding sparse point-annotated masks into dense masks for remote sensing images, where dense annotations are expensive.",
        [("The objective is to expand point-annotated sparse masks to dense masks.", "normalized", 3, "p3-c5",
          "The objective of the proposed method is to expand the point annotated sparse masks to dense masks.")],
    ),
    "Key findings": (
        "The framework beats competing methods on DLRSD and DeepGlobe, with gains from prototype refinement, mask fusion and self-training.",
        [("The method achieves 64.86 mIoU on DLRSD, a +6% gain over PENet.", "normalized", 7, "p7-c9",
          "passes all competing methods, achieving 64.86 mIoU. This corresponds to a notable gain of +6% mIoU over PENet, the strongest baseline."),
         ("The method achieves 59.31% mIoU on DeepGlobe, 5% above PENet.", "exact", 7, "p7-c11",
          "The proposed method achieves an mIoU of 59.31%, outperforming PENet by a significant 5%.")],
    ),
}

left, right = st.columns([0.34, 0.66], gap="large")
with left:
    with st.container(border=True):
        style.panel_title("Paper & options", "Public papers only. Text-based PDFs.")
        st.file_uploader("Research paper (PDF)", type=["pdf"])
        st.selectbox("Prompt", ["Chain of Thought", "Baseline", "Compare both"])
        st.caption("Lists every number first, then chooses the main findings.")
        st.text_area("Refine (optional)", placeholder="For example: emphasize the study design.", height=90)
        st.checkbox("I confirm this paper is public and not confidential (text is sent to Gemini; the free tier may use submitted data).", value=True)
        st.button("Summarize", type="primary", use_container_width=True)
        st.button("Refine summary", use_container_width=True)

with right:
    t1, t2, t3 = st.tabs(["Summary", "How it works", "Safety & limits"])
    with t1:
        st.caption("PREVIEW · sample values from one real Chain of Thought run")
        with st.status("Pipeline finished", state="complete", expanded=False):
            st.write("Extracted text from 9 pages · Split into chunks · Retrieved chunks for 4 sections · Called Gemini · Verified quotes")
        m = st.columns(5)
        m[0].metric("Findings", 7); m[1].metric("Verified", 7); m[2].metric("Flagged", 0)
        m[3].metric("Pages cited", 4); m[4].metric("Time", "3.4 s")
        style.status_legend()
        for name, (summary, findings) in SAMPLE.items():
            with st.container(border=True):
                style.section_header(name, summary, len(findings))
                for statement, status, page, chunk, quote in findings:
                    style.finding_card(statement, status, page, chunk)
                    with st.expander("Show quote"):
                        style.quote_block(quote)
                with st.expander("Evidence retrieved for this section"):
                    st.caption("Chunk id · page · BM25 score (filled in by the real app)")
        with st.container(border=True):
            style.section_header("Limitations", "The paper does not state limitations explicitly.", 0)
            st.markdown("**Future work** (listed separately, not as a limitation)")
            style.finding_card("Future work may explore larger foundation models and multimodal encoders for LiDAR and SAR.", "normalized", 8, "p8-c3")
        style.callout("AI-generated summary. Check quotes and page numbers against the paper before citing it. "
                      "For medical, legal or financial papers, get expert review before acting.", kind="note", title="Review before use.")
        st.download_button("Download summary (Markdown)", "sample", file_name="summary.md")
    with t2:
        render_how_it_works("preview_prompts")
    with t3:
        render_safety()

style.footer()
