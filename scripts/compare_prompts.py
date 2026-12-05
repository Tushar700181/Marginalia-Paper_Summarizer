from __future__ import annotations

import argparse
from pathlib import Path

from research.config import load_settings
from research.log import setup_logging
from research.pdf import extract_pdf_pages
from research.run_store import save_run
from research.summarizer import PromptRun, compare_pages


def _prompt_run_data(run: PromptRun) -> dict:
    return {
        "elapsed_seconds": run.elapsed_seconds,
        "error": run.error,
        "summary": run.summary.model_dump(mode="json") if run.summary else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare baseline and Chain of Thought prompts on two PDFs.")
    parser.add_argument("pdfs", nargs=2, type=Path, help="Exactly two PDF paths")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    settings = load_settings()
    setup_logging(settings.logging_level, settings.secret_values())
    for path in args.pdfs:
        content = path.read_bytes()
        pages = extract_pdf_pages(path.name, content, max_bytes=settings.app.max_pdf_bytes)
        comparison = compare_pages(pages, path.name, settings)
        output_path = save_run(
            path.name,
            "compare",
            {
                "baseline": _prompt_run_data(comparison.baseline),
                "cot": _prompt_run_data(comparison.cot),
            },
            run_dir=args.output_dir,
        )
        print(f"Saved comparison run for {path.name} to {output_path}")


if __name__ == "__main__":
    main()
