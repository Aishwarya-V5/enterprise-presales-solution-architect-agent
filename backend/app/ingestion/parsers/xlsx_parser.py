
from pathlib import Path

from openpyxl import load_workbook

from app.ingestion.parsers.pdf_parser import DocumentParsingError
from app.ingestion.schemas import (
    ExtractedBlock,
    ParsedDocument,
    SourceLocation,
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
            for worksheet in workbook.worksheets:
                rows: list[str] = []
                populated_cells: list[str] = []

                for row in worksheet.iter_rows():
                    values = [
                        str(cell.value).strip()
                        if cell.value is not None
                        else ""
                        for cell in row
                    ]

                    if any(values):
                        rows.append(" | ".join(values))

                        for cell in row:
                            if cell.value is not None:
                                populated_cells.append(cell.coordinate)

                if not rows:
                    continue

                content = "\n".join(rows)

                blocks.append(
                    ExtractedBlock(
                        block_type="table",
                        content=content,
                        sequence=len(blocks),
                        source=SourceLocation(
                            filename=file_path.name,
                            file_type="xlsx",
                            sheet_name=worksheet.title,
                            cell_range=(
                                f"{populated_cells[0]}:"
                                f"{populated_cells[-1]}"
                            ),
                        ),
                    )
                )

            return ParsedDocument(
                filename=file_path.name,
                file_type="xlsx",
                blocks=blocks,
                total_sheets=len(workbook.worksheets),
            )

        finally:
            workbook.close()

    except Exception as exc:
        raise DocumentParsingError(
            f"Unable to parse XLSX: {file_path.name}"
        ) from exc
