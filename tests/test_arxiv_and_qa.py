from __future__ import annotations

import pytest

from research.arxiv import fetch_arxiv_pdf, parse_arxiv_id
from research.models import AnswerResponse, Finding
from research.pdf import PdfInputError, PdfPage
from research.qa import ask_paper
from research.summarizer import prepare_summary
from tests.test_summarizer import _settings


@pytest.mark.parametrize("text, expected", [
    ("1706.03762", "1706.03762"),
    ("arXiv:2310.06825v2", "2310.06825v2"),
    ("https://arxiv.org/abs/1706.03762", "1706.03762"),
    ("https://arxiv.org/pdf/1706.03762v7.pdf", "1706.03762v7"),
    ("arxiv.org/abs/hep-th/9901001", "hep-th/9901001"),
])
def test_parse_arxiv_id_accepts_ids_and_links(text: str, expected: str) -> None:
    assert parse_arxiv_id(text) == expected


@pytest.mark.parametrize("text", ["", "hello", "https://evil.example/abs/1706.03762", "https://arxiv.org.evil.com/abs/1706.03762", "../../etc"])
def test_parse_arxiv_id_rejects_other_input(text: str) -> None:
    with pytest.raises(PdfInputError):
        parse_arxiv_id(text)


def test_fetch_only_requests_arxiv_pdf_url() -> None:
    urls: list[str] = []

    def fake_fetch(url: str, max_bytes: int, timeout: float) -> bytes:
        urls.append(url)
        return b"%PDF-1.4 fake"

    name, content = fetch_arxiv_pdf("https://arxiv.org/abs/1706.03762", max_bytes=1000, fetch=fake_fetch)
    assert urls == ["https://arxiv.org/pdf/1706.03762"]
    assert name == "arXiv-1706.03762.pdf"
    assert content.startswith(b"%PDF-")


PAGE = (
    "We evaluate the model on the CIFAR-10 dataset and the ImageNet dataset. "
    "The proposed network reaches 91 percent accuracy on CIFAR-10 after training. "
    "Training used four GPUs for two days with a batch size of 128 images. "
) * 3


def _prepared():
    return prepare_summary([PdfPage(number=3, text=PAGE)], _settings())


def test_ask_paper_checks_quotes_and_reports_evidence() -> None:
    prepared = _prepared()
    prompts: list[str] = []

    def fake_llm(prompt, schema, *, purpose):
        prompts.append(prompt)
        assert schema is AnswerResponse and purpose == "ask_paper"
        chunk_id = next(iter(prepared.chunks_by_id))
        return AnswerResponse(answerable=True, answer="CIFAR-10 and ImageNet.", findings=[
            Finding(claim="Uses CIFAR-10", chunk_id=chunk_id,
                    quote="We evaluate the model on the CIFAR-10 dataset and the ImageNet dataset."),
            Finding(claim="Invented", chunk_id=chunk_id, quote="The model was trained on the moon for ten years."),
        ])

    answer = ask_paper(prepared, "  Which dataset   was used? ", _settings(), llm=fake_llm)
    assert answer.question == "Which dataset was used?"
    assert "Which dataset was used?" in prompts[0]
    assert [f.verification_status for f in answer.findings] == ["exact", "not_found"]
    assert answer.findings[0].page_number == 3
    assert answer.evidence and all(page == 3 for _, page, _ in answer.evidence)


def test_ask_paper_skips_llm_when_nothing_matches_and_drops_findings_if_unanswerable() -> None:
    prepared = _prepared()

    def never(*args, **kwargs):
        raise AssertionError("LLM must not be called")

    answer = ask_paper(prepared, "zebra xylophone", _settings(), llm=never)
    assert not answer.answerable and answer.findings == [] and answer.evidence == []

    def unanswerable(prompt, schema, *, purpose):
        chunk_id = next(iter(prepared.chunks_by_id))
        return AnswerResponse(answerable=False, answer="Not in the paper.",
                              findings=[Finding(claim="x", chunk_id=chunk_id, quote="We evaluate the model")])

    answer = ask_paper(prepared, "What dataset size?", _settings(), llm=unanswerable)
    assert not answer.answerable and answer.findings == []

    with pytest.raises(ValueError):
        ask_paper(prepared, "   ", _settings(), llm=never)
