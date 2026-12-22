
from pathlib import Path

from docx import Document as WordDocument

from app.ingestion.parsers.docx_parser import parse_docx


def test_parse_docx_extracts_paragraphs_and_tables(tmp_path: Path) -> None:
    file_path = tmp_path / "sample_rfp.docx"

    document = WordDocument()
    document.add_paragraph(
        "The solution must support 100 virtual machines."
    )

    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Component"
    table.cell(0, 1).text = "Requirement"
    table.cell(1, 0).text = "Storage"
    table.cell(1, 1).text = "100 TB"

    document.save(file_path)

    result = parse_docx(file_path)

    assert result.file_type == "docx"
    assert len(result.blocks) == 2

    assert result.blocks[0].block_type == "text"
    assert "100 virtual machines" in result.blocks[0].content

    assert result.blocks[1].block_type == "table"
    assert "100 TB" in result.blocks[1].content

    assert result.blocks[0].sequence == 0
    assert result.blocks[1].sequence == 1


def test_parse_docx_preserves_heading_list_and_mixed_order(tmp_path: Path) -> None:
    file_path = tmp_path / "structured.docx"
    document = WordDocument()
    document.add_heading("Architecture", level=1)
    document.add_paragraph("The solution is deployed in a cluster.")
    document.add_paragraph("Install networking prerequisites.", style="List Bullet")
    document.add_table(rows=2, cols=2)
    document.tables[0].cell(0, 0).text = "Component"
    document.tables[0].cell(0, 1).text = "Capacity"
    document.tables[0].cell(1, 0).text = "Storage"
    document.tables[0].cell(1, 1).text = "100 TB"
    document.save(file_path)

    result = parse_docx(file_path)

    types = [block.block_type for block in result.blocks]
    assert types == ["heading", "text", "list", "table"]
    assert result.blocks[0].metadata.heading_level == 1
    assert result.blocks[0].metadata.heading_path == ["Architecture"]
    assert result.blocks[2].metadata.list_type == "unordered"
    assert result.blocks[3].metadata.table.headers == ["Component", "Capacity"]
    assert result.blocks[3].metadata.table.rows == [["Storage", "100 TB"]]
