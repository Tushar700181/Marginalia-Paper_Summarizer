from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

import app as app_module


def _button(app_test: AppTest, label: str):
    return next(button for button in app_test.button if button.label == label)


def test_llm_submission_requires_public_paper_confirmation() -> None:
    project_root = Path(__file__).resolve().parents[1]
    app_test = AppTest.from_file(str(project_root / "app.py")).run()

    assert app_test.checkbox[0].label == app_module.CONFIRM_LABEL
    assert _button(app_test, "Summarize").disabled
    assert _button(app_test, "Refine summary").disabled

    app_test.checkbox[0].check().run()

    assert not _button(app_test, "Summarize").disabled
    assert not _button(app_test, "Refine summary").disabled


def test_app_has_ask_the_paper_tab() -> None:
    project_root = Path(__file__).resolve().parents[1]
    app_test = AppTest.from_file(str(project_root / "app.py")).run()

    labels = [tab.label for tab in app_test.tabs]
    assert {"Upload PDF", "From arXiv", "Summary", "Ask the paper"} <= set(labels)


def test_example_paper_loads_and_confirms_without_widget_error(monkeypatch) -> None:
    import research.arxiv

    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key-123")
    monkeypatch.setattr(
        research.arxiv, "fetch_arxiv_pdf", lambda text, **kwargs: (f"arXiv-{text}.pdf", b"%PDF-1.4 fake")
    )
    project_root = Path(__file__).resolve().parents[1]
    app_test = AppTest.from_file(str(project_root / "app.py")).run()
    example = next(b for b in app_test.button if b.key == "example_1706.03762")
    app_test = example.click().run()

    assert not app_test.exception
    assert app_test.session_state["pdf_name"] == "arXiv-1706.03762.pdf"
    assert app_test.checkbox[0].value is True
    assert not _button(app_test, "Summarize").disabled
