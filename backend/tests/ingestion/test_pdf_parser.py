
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


def test_parse_pdf_preserves_pages_and_structural_metadata(tmp_path: Path) -> None:
    file_path = tmp_path / "structured.pdf"
    with pymupdf.open() as pdf:
        first = pdf.new_page()
        first.insert_text((72, 72), "1. Deployment Overview", fontsize=18)
        first.insert_text((72, 100), "The deployment supports clustered storage.")
        first.insert_text((72, 128), "• Verify network connectivity")
        second = pdf.new_page()
        second.insert_text((72, 72), "Requirements")
        second.insert_text((72, 100), "The second page contains a requirement.")
        pdf.save(file_path)

    result = parse_pdf(file_path)

    assert result.parser_version.startswith("pdf-pymupdf")
    assert {block.source.page_number for block in result.blocks} == {1, 2}
    headings = [block for block in result.blocks if block.block_type == "heading"]
    lists = [block for block in result.blocks if block.block_type == "list"]
    assert headings
    assert lists
    assert result.blocks[0].metadata.heading_path


def test_parse_scanned_pdf_records_extraction_warning(tmp_path: Path) -> None:
    file_path = tmp_path / "scanned.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(file_path)

    with pytest.raises(DocumentParsingError):
        parse_pdf(file_path)
