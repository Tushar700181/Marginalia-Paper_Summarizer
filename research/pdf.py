"""PDF input validation and page-preserving text extraction."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from pydantic import BaseModel
from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PdfInputError(ValueError):
    """A PDF could not be accepted or did not contain extractable text."""


class PdfPage(BaseModel):
    number: int
    text: str


def extract_pdf_pages(
    file_name: str | None,
    content: bytes | None,
    *,
    max_bytes: int,
) -> list[PdfPage]:
    if not file_name or content is None:
        raise PdfInputError("Choose a PDF file to summarize.")
    if Path(file_name).suffix.lower() != ".pdf":
        raise PdfInputError("The uploaded file must have a .pdf extension.")
    if not content:
        raise PdfInputError("The uploaded PDF is empty.")
    if len(content) > max_bytes:
        raise PdfInputError(f"The PDF exceeds the {max_bytes:,}-byte upload limit.")
    if b"%PDF-" not in content[:1024]:
        raise PdfInputError("The selected file is not a valid PDF.")

    try:
        reader = PdfReader(BytesIO(content))
        if reader.is_encrypted:
            raise PdfInputError("Password-protected PDFs are not supported.")
        pages = [PdfPage(number=index, text=(page.extract_text() or "").strip())
                 for index, page in enumerate(reader.pages, start=1)]
    except (PdfReadError, ValueError) as exc:
        if isinstance(exc, PdfInputError):
            raise
        raise PdfInputError("The PDF could not be read. Check that the file is not damaged.") from None

    if not any(page.text for page in pages):
        raise PdfInputError("No selectable text was found. Scanned PDFs need OCR before summarizing.")
    return pages
