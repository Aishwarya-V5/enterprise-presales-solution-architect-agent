
from pathlib import Path

import pymupdf
import pytest

from app.ingestion.parsers.pdf_parser import (
    DocumentParsingError,
    parse_pdf,
)


@pytest.fixture
def sample_pdf(tmp_path: Path) -> Path:
    file_path = tmp_path / "sample_rfp.pdf"

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text(
            (72, 72),
            "RFP Requirement: The solution must support 100 virtual machines.",
        )
        pdf.save(file_path)

    return file_path


def test_parse_pdf_extracts_text(sample_pdf: Path) -> None:
    result = parse_pdf(sample_pdf)

    assert result.filename == "sample_rfp.pdf"
    assert result.file_type == "pdf"
    assert result.total_pages == 1
    assert len(result.blocks) == 1

    block = result.blocks[0]
    assert block.block_type == "text"
    assert "100 virtual machines" in block.content
    assert block.sequence == 0
    assert block.source.page_number == 1


def test_parse_pdf_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DocumentParsingError):
        parse_pdf(tmp_path / "missing.pdf")
