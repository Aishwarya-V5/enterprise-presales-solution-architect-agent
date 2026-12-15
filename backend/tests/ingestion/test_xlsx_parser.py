
from pathlib import Path

from openpyxl import Workbook

from app.ingestion.parsers.xlsx_parser import parse_xlsx


def test_parse_xlsx_extracts_worksheet_data(tmp_path: Path) -> None:
    file_path = tmp_path / "sample_boq.xlsx"

    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "Compute Requirements"

    worksheet.append(["Component", "Quantity"])
    worksheet.append(["Virtual Machines", 100])
    worksheet.append(["CPU Cores", 800])

    workbook.save(file_path)
    workbook.close()

    result = parse_xlsx(file_path)

    assert result.file_type == "xlsx"
    assert result.total_sheets == 1
    assert len(result.blocks) == 1

    block = result.blocks[0]

    assert block.block_type == "table"
    assert block.source.sheet_name == "Compute Requirements"
    assert block.source.cell_range == "A1:B3"
    assert "Virtual Machines" in block.content
    assert "800" in block.content
    assert block.sequence == 0
