# UI pack: how to plug it into app.py

Files in this pack:
- `ui/style.py`: CSS, hero header, cards, status chips, callouts, empty state, footer
- `ui/diagrams.py`: Graphviz flowcharts (pipeline, Baseline flow, CoT flow, quote check)
- `ui/explain.py`: the "How it works" and "Safety & limits" tabs (shows the real prompt files)
- `.streamlit/config.toml`: theme
- `ui_preview.py`: design preview with SAMPLE data (`streamlit run ui_preview.py`). Not the real app.
- `preview_prompts/`: placeholders used only by the preview

## Prompt to paste into Copilot

```
In ~/projects/paper_summarizer I added a ui/ package, .streamlit/config.toml and
ui_preview.py (a design preview with sample data). Rewire app.py to use this design.
Keep ALL existing behaviour, validation, compare mode, saved runs and tests working.
Read ui/style.py, ui/explain.py, ui/diagrams.py and ui_preview.py first.

1. Top of app.py: st.set_page_config(page_title="AI Research Paper Summarizer",
   page_icon="📄", layout="wide") as the first Streamlit call, then style.inject_css(),
   then style.hero(model_name=<the configured GEMINI_MODEL>).
2. Layout exactly like ui_preview.py: left column (0.34) = a bordered container with
   style.panel_title("Paper & options", ...), uploader, prompt select + one-line caption
   explaining the chosen option, refine box, confirmation checkbox, Summarize button
   (type="primary", full width), Refine button (full width).
   Right column (0.66) = tabs "Summary", "How it works", "Safety & limits".
3. "How it works" tab: render_how_it_works("prompts"). "Safety & limits" tab: render_safety().
4. Summary tab:
   - No result yet: style.empty_state().
   - While running: st.status with REAL counts from the pipeline (pages extracted, chunks
     made, sections retrieved, model called, quotes verified X/Y).
   - Metrics row (st.metric x5): Findings, Verified, Flagged, Pages cited, Time — real values.
   - style.status_legend().
   - Each section in st.container(border=True): style.section_header(name, summary, n);
     each finding: style.finding_card(statement, status, page, chunk_id) where status is
     "exact" | "normalized" | "flagged" mapped from our verification result (citation-
     corrected and page-fallback matches count as "normalized"); then
     st.expander("Show quote") with style.quote_block(quote).
   - Per section: st.expander("Evidence retrieved for this section") listing the chunk ids,
     pages and BM25 scores actually sent to the model (expose them from the summarizer if
     needed).
   - Limitations: show the "does not state limitations explicitly" text and the future
     work list under a "Future work" label, as in the preview.
   - document_note -> style.callout(..., kind="warn"); refinement_assumption ->
     kind="info"; unsupported-refinement notice -> kind="warn" (only when a refinement
     was entered); human review note -> kind="note", title="Review before use.".
   - st.download_button with a Markdown export (sections, findings, pages, quotes).
   - CoT runs: show reasoning_notes in st.expander("Model's reasoning steps").
5. Compare mode: metrics comparison table on top, then two columns, each rendering the
   same section cards as above.
6. style.footer() at the very end.
7. Check that the labels in ui/diagrams.py (cot_flow_dot, verification_dot) match what
   prompts/cot.txt and the quote checker actually do. If not, edit the labels to match the
   code. Do not change the code to match the diagram.
8. If the installed Streamlit is too old for a parameter used in ui/ (e.g. wrap_lines,
   border=True), remove that parameter rather than upgrading.

No invented numbers anywhere in the UI. Run .venv/bin/pytest -q (update UI tests if
needed). Don't touch ~/projects/deep_research. No commits. List changed files.
```
