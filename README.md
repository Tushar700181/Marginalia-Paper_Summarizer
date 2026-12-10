# Marginalia

*A research paper summarizer that pins every claim to a quote on its page.*

[![CI](https://github.com/Tushar700181/Marginalia-Paper_Summarizer/actions/workflows/ci.yml/badge.svg)](https://github.com/Tushar700181/Marginalia-Paper_Summarizer/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/demo-streamlit.app-FF4B4B?logo=streamlit&logoColor=white)](https://paper--summarizer.streamlit.app/)
![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)

**Evidence-grounded summaries of research papers that you can check.** Upload a PDF (or paste an
arXiv link) and get Problem, Method, Key findings and Limitations. Every finding carries the
page number and an exact quote, and every quote is verified against the PDF text in plain Python
before you see it. You can also **ask the paper questions**, with the same quote checking.

**Live demo:** https://paper--summarizer.streamlit.app/ (free tier; it may take ~30 s to wake up)

![Home screen](docs/images/home.png)

## Why this is different from "paste a PDF into a chatbot"

| Problem with plain LLM summaries | What this app does |
| --- | --- |
| Hallucinated facts and quotes | The model must quote the paper word for word; Python looks for each quote in the source chunk (exact → formatting-normalized → adjacent page) and marks it **exact**, **normalized** or **flagged** |
| No idea where a claim came from | Every finding shows page number and chunk id; each section lists the retrieved chunks and their BM25 scores |
| Whole paper sent to the model | BM25 retrieves the top chunks **per section**, so the prompt holds only the relevant evidence |
| Prompt injection inside a PDF | Paper text is wrapped as untrusted `<document_chunk>` data and the prompt tells the model to ignore instructions in it |
| Free-tier rate limits | Paced requests, exponential backoff, and automatic fallback from Gemini to Groq |
| Unstructured output | One JSON request validated by Pydantic; invalid replies are re-prompted with the validation errors |

## Features

- **Summarize** into four sections, with a Baseline prompt, a Chain-of-Thought prompt (writes an
  auditable evidence inventory of datasets, numbers and comparisons first), or **Compare both** on
  the same evidence, side by side with metrics.
- **Ask the paper**: question → BM25 over all chunks → answer with verified supporting quotes. If
  the retrieved text does not answer it, the app says so instead of answering from general knowledge.
- **arXiv input**: paste `1706.03762` or an `arxiv.org/abs/...` link. Only arxiv.org is ever
  contacted, and the ID is validated first.
- **Refine** a summary ("emphasize the study design"); requests the paper can't support are flagged.
- **Safety notes**: non-research documents, and medical/legal/financial papers, get a warning.
- **Markdown export** of the summary with pages, quotes and verification status.
- **Public-demo mode** (`DEMO_MODE=1`): per-visit caps so one visitor can't use the shared free quota.

## Architecture

```mermaid
flowchart LR
    A[PDF upload<br/>or arXiv ID] --> B[Validate + extract<br/>text per page<br/>pypdf]
    B --> C[Page-aware chunks<br/>p3-c1, p3-c2 ...]
    C --> D{BM25 retrieval}
    D -->|top chunks per section| E[Summary prompt<br/>Baseline / CoT]
    D -->|top chunks for question| F[Ask prompt]
    E --> G[call_llm<br/>pacing · backoff · JSON retry]
    F --> G
    G --> H[(Gemini)]
    G -.->|429 / 503| I[(Groq fallback)]
    G --> J[Pydantic validation]
    J --> K[Quote verifier<br/>exact → normalized → adjacent page]
    K --> L[Streamlit UI<br/>cards · metrics · evidence · export]
```

| Module | Responsibility |
| --- | --- |
| `research/pdf.py` | Input validation (type, size, encryption, scanned) and page-preserving extraction |
| `research/evidence/chunking.py`, `bm25.py` | Paragraph chunking with exact character offsets, and a small BM25 implementation (no vector DB) |
| `research/evidence/quotes.py` | Quote matching that tolerates PDF spacing, quote-mark and dash differences but not changed words or numbers |
| `research/summarizer.py` | Per-section retrieval, one structured LLM call, quote checking, prompt comparison |
| `research/qa.py` | "Ask the paper" retrieval, answer and quote checking |
| `research/llm.py` | Provider-agnostic `call_llm(prompt, schema)`: pacing, backoff, validation retries, Gemini→Groq fallback |
| `research/providers/` | Gemini (google-genai SDK) and Groq (stdlib HTTP, OpenAI-compatible) adapters |
| `research/log.py` | Logging that masks API keys in every line |
| `prompts/` | Prompt templates, kept out of code |
| `ui/` | Styling, diagrams and the "How it works" / "Safety & limits" tabs |

The app explains itself too: the **How it works** tab shows the pipeline, both prompts in full,
and the verification flow.

![How it works tab](docs/images/how-it-works.png)

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # add GEMINI_API_KEY (free: https://aistudio.google.com/apikey)
streamlit run app.py
```

`GROQ_API_KEY` (free: https://console.groq.com/keys) is optional; with it, Gemini rate limits fall
back to Groq automatically. All tunables (chunk sizes, BM25 parameters, retries, match threshold)
are in [`config.toml`](config.toml).

### Docker

```bash
docker build -t marginalia .
docker run -p 8501:8501 --env-file .env marginalia
```

## Deploy (free, Streamlit Community Cloud)

1. On [share.streamlit.io](https://share.streamlit.io), create an app from this repo, branch `main`, file `app.py`.
2. In **App settings → Secrets**, paste (see [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example)):
   ```toml
   GEMINI_API_KEY = "..."
   GROQ_API_KEY = "..."   # optional
   DEMO_MODE = "1"
   ```
3. Save. The app restarts, and every push to `main` redeploys it.

## Tests and CI

```bash
pip install -r requirements-dev.txt
pytest -q        # no network: every LLM call is replaced by a fake
ruff check .
```

The suite covers PDF validation, chunking, BM25 ranking, quote matching edge cases, the full
summarize and compare pipelines, Ask-the-paper, arXiv ID parsing, the Groq adapter, provider
fallback, config loading and the Streamlit UI (via `streamlit.testing`). GitHub Actions runs lint,
tests and a Docker build on every push.

Compare prompts offline on your own papers (saved as JSON under `runs/`):

```bash
python scripts/compare_prompts.py paper1.pdf paper2.pdf
```

## Limitations

- A verified quote proves the text exists in the paper, not that it supports the claim.
- Only text is read: tables, figures and scanned PDFs (no OCR) are not covered.
- BM25 matches words, not meaning; unusual wording can make retrieval miss a section.
- Paper text is sent to Google Gemini (or Groq). Free tiers may use submitted data, so use public,
  non-confidential papers only.

Design rules the code follows are in [`docs/engineering-rules.md`](docs/engineering-rules.md).
