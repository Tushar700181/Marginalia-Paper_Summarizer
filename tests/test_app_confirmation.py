from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_gemini_submission_requires_public_paper_confirmation() -> None:
    project_root = Path(__file__).resolve().parents[1]
    app_test = AppTest.from_file(str(project_root / "app.py")).run()

    assert app_test.checkbox[0].label == (
        "I confirm this paper is publicly available and not confidential "
        "(the text is sent to Gemini, whose free tier may use submitted data)."
    )
    assert app_test.button[0].disabled
    assert app_test.button[1].disabled

    app_test.checkbox[0].check().run()

    assert not app_test.button[0].disabled
    assert not app_test.button[1].disabled
