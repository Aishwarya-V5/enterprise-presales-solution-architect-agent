
from pathlib import Path
import re

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from openpyxl.utils.cell import column_index_from_string

from app.ingestion.parsers.pdf_parser import DocumentParsingError
from app.ingestion.schemas import (
    BlockMetadata,
    ExtractedBlock,
    ParsedDocument,
    SourceLocation,
    TableData,
    TableCell,
)

PARSER_VERSION = "xlsx-openpyxl-structural-v1"


def _populated_range(coordinates: list[str]) -> str:
    if not coordinates:
        return "A1"
    rows = []
    columns = []
    for coordinate in coordinates:
        match = re.fullmatch(r"([A-Z]+)([1-9][0-9]*)", coordinate)
        if not match:
            continue
        columns.append(column_index_from_string(match[1]))
        rows.append(int(match[2]))
    if not rows:
        return "A1"
    return (
        f"{get_column_letter(min(columns))}{min(rows)}:"
        f"{get_column_letter(max(columns))}{max(rows)}"
    )


def parse_xlsx(file_path: Path) -> ParsedDocument:
    file_path = Path(file_path)

    if not file_path.is_file():
        raise DocumentParsingError("XLSX file does not exist.")

    blocks: list[ExtractedBlock] = []

    try:
        workbook = load_workbook(
            file_path,
            read_only=True,
            data_only=True,
        )

        try:
            formula_workbook = load_workbook(
                file_path,
                read_only=False,
                data_only=False,
            )
            for worksheet in workbook.worksheets:
                rows: list[str] = []
                populated_cells: list[str] = []
                table_rows: list[list[str]] = []
                table_cells: list[TableCell] = []
                formula_cells: dict[str, str] = {}
                formula_sheet = formula_workbook[worksheet.title]

                for row_index, row in enumerate(worksheet.iter_rows(), 1):
                    values = []
                    for column_index, cell in enumerate(row, 1):
                        coordinate = f"{get_column_letter(column_index)}{row_index}"
                        formula_cell = formula_sheet[coordinate]
                        formula = (
                            formula_cell.value
                            if isinstance(formula_cell.value, str)
                            and formula_cell.value.startswith("=")
                            else None
                        )
                        if formula:
                            formula_cells[coordinate] = formula
                            values.append(formula)
                        elif cell.value is not None:
                            values.append(str(cell.value).strip())
                        else:
                            values.append("")

                    if any(values):
                        while values and not values[-1]:
                            values.pop()
                        rows.append(" | ".join(values))
                        table_rows.append(values)

                        for column_index, cell in enumerate(row, 1):
                            coordinate = f"{get_column_letter(column_index)}{row_index}"
                            formula_cell = formula_sheet[coordinate]
                            formula = (
                                formula_cell.value
                                if isinstance(formula_cell.value, str)
                                and formula_cell.value.startswith("=")
                                else None
                            )
                            if cell.value is not None or formula:
                                populated_cells.append(coordinate)
                            if cell.value is not None or formula:
                                table_cells.append(TableCell(
                                    row=row_index - 1,
                                    column=column_index - 1,
                                    value=(
                                        formula
                                        if formula
                                        else str(cell.value).strip()
                                    ),
                                    coordinate=coordinate,
                                    formula=formula,
                                ))

                if not rows:
                    continue

                content = "\n".join(rows)
                headers = table_rows[0] if table_rows else []
                data_rows = table_rows[1:] if table_rows else []
                table_data = TableData(
                    table_id=f"xlsx-{worksheet.title}",
                    headers=headers,
                    rows=data_rows,
                    cells=table_cells,
                    merged_cells=[
                        str(merged_range)
                        for merged_range in formula_sheet.merged_cells.ranges
                    ],
                    sheet_name=worksheet.title,
                    cell_range=_populated_range(populated_cells),
                )

                blocks.append(
                    ExtractedBlock(
                        block_type="table",
                        content=content,
                        sequence=len(blocks),
                        source=SourceLocation(
                            filename=file_path.name,
                            file_type="xlsx",
                            workbook_name=file_path.name,
                            sheet_name=worksheet.title,
                            cell_range=_populated_range(populated_cells),
                        ),
                        metadata=BlockMetadata(
                            document_title=file_path.stem,
                            document_type="xlsx",
                            heading_path=[worksheet.title],
                            section_id=f"sheet:{worksheet.title}",
                            extraction_method="openpyxl.worksheet",
                            extraction_warnings=(
                                ["merged cells or formulas are preserved as table metadata"]
                                if table_data.merged_cells or formula_cells else []
                            ),
                            parser_version=PARSER_VERSION,
                            table=table_data,
                        ),
                    )
                )
            formula_workbook.close()

            return ParsedDocument(
                filename=file_path.name,
                file_type="xlsx",
                blocks=blocks,
                total_sheets=len(workbook.worksheets),
                document_title=file_path.stem,
                document_type="xlsx",
                parser_version=PARSER_VERSION,
                extraction_warnings=[
                    "a worksheet contains no populated cells"
                ] if len(blocks) < len(workbook.worksheets) else [],
            )

        finally:
            workbook.close()

    except Exception as exc:
        raise DocumentParsingError(
            f"Unable to parse XLSX: {file_path.name}"
        ) from exc
