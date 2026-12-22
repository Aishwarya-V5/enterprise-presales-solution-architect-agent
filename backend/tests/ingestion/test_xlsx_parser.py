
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


def test_parse_xlsx_preserves_headers_empty_cells_formulas_and_merges(tmp_path: Path) -> None:
    file_path = tmp_path / "structured.xlsx"
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "Sizing"
    worksheet.append(["Component", "Quantity", "Unit"])
    worksheet.append(["Virtual Machines", 100, "VM"])
    worksheet.append(["CPU Cores", "=B2*8", "cores"])
    worksheet["A4"] = "Notes"
    worksheet["B4"] = None
    worksheet.merge_cells("A5:C5")
    worksheet["A5"] = "Combined Requirements"
    workbook.save(file_path)
    workbook.close()

    result = parse_xlsx(file_path)
    block = result.blocks[0]

    assert block.source.sheet_name == "Sizing"
    assert block.metadata.table.headers == ["Component", "Quantity", "Unit"]
    assert block.metadata.table.rows[0] == ["Virtual Machines", "100", "VM"]
    assert block.metadata.table.rows[1][1] == "=B2*8"
    formula = next(
        cell for cell in block.metadata.table.cells
        if cell.coordinate == "B3"
    )
    assert formula.formula == "=B2*8"
    assert "A5:C5" in block.metadata.table.merged_cells
