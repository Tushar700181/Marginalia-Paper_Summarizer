# AI Research Paper Summarizer

Upload a text-based PDF to get evidence-grounded Problem, Method, Key findings, and
Limitations summaries. Each finding shows its PDF page, quote, and Python verification
status. BM25 selects evidence independently for each section; one Gemini JSON request
produces all four sections.

The wide Streamlit interface includes live pipeline progress, retrieved-chunk details,
summary metrics, a Markdown download, a process explanation, and safety notes.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Add GEMINI_API_KEY to .env
streamlit run app.py
```

Scanned/image-only PDFs need OCR first. Before sending a paper, confirm it is publicly
available and non-confidential; its text is sent to Gemini, whose free tier may use
submitted data. Summaries are AI-generated: check quotes and page numbers against the
paper before citing, and get expert review before acting on medical, legal, or financial
papers.

## Compare prompts

```bash
python scripts/compare_prompts.py paper1.pdf paper2.pdf
```

The script retrieves evidence once per PDF, then runs the baseline and Chain of
Thought prompts in sequence. Each PDF's comparison is saved as a timestamped JSON
file in `runs/`. The Chain of Thought output includes an evidence inventory of
datasets, numeric results, and comparisons.

## Tests

```bash
pytest -q
```
