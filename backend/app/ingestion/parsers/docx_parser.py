
from pathlib import Path
import re

from docx import Document as WordDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.ingestion.parsers.pdf_parser import DocumentParsingError
from app.ingestion.schemas import (
    BlockMetadata,
    ExtractedBlock,
    ParsedDocument,
    SourceLocation,
    TableData,
)

PARSER_VERSION = "docx-python-docx-structural-v1"

def _heading_level(paragraph: Paragraph) -> int | None:
    style_name = (paragraph.style.name or "").lower()
    match = re.match(r"heading\s*(\d+)", style_name)
    if match:
        return int(match[1])
    if style_name == "title":
        return 1
    return None


def _list_kind(paragraph: Paragraph) -> tuple[str | None, int | None]:
    style_name = (paragraph.style.name or "").lower()
    if "list bullet" in style_name:
        return "unordered", 1
    if "list number" in style_name:
        return "ordered", 1
    ppr = paragraph._p.pPr
    if ppr is None or ppr.numPr is None:
        return None, None
    ilvl = ppr.numPr.ilvl
    level = int(ilvl.val) + 1 if ilvl is not None else 1
    return "ordered", level


def _table_text(table: Table) -> str:
    rows = [
        " | ".join(cell.text.strip() for cell in row.cells)
        for row in table.rows
    ]
    return "\n".join(rows).strip()

def parse_docx(file_path: Path) -> ParsedDocument:
    file_path = Path(file_path)

    if not file_path.is_file():
        raise DocumentParsingError("DOCX file does not exist.")

    try:
        document = WordDocument(file_path)
        blocks = []
        extraction_warnings = []

        paragraph_index = 0
        table_index = 0
        heading_path: list[str] = []
        section_counter = 0

        for element in document.element.body.iterchildren():

            if isinstance(element, CT_P):
                current_index = paragraph_index
                paragraph_index += 1

                paragraph = Paragraph(element, document)
                content = paragraph.text.strip()

                if not content:
                    continue

                heading_level = _heading_level(paragraph)
                list_type, list_level = _list_kind(paragraph)
                style_name = (paragraph.style.name or "").lower()
                if heading_level:
                    block_type = "heading"
                    if len(heading_path) >= heading_level:
                        heading_path = heading_path[:heading_level - 1]
                    heading_path.append(content)
                    section_counter += 1
                elif list_type:
                    block_type = "list"
                elif style_name in {"caption", "caption text"} or re.match(
                    r"^(figure|fig\.|table)\s+\d", content, re.I
                ):
                    block_type = "caption"
                else:
                    block_type = "text"

                blocks.append(
                    ExtractedBlock(
                        block_type=block_type,
                        content=content,
                        sequence=len(blocks),
                        source=SourceLocation(
                            filename=file_path.name,
                            file_type="docx",
                            paragraph_index=current_index,
                        ),
                        metadata=BlockMetadata(
                            document_title=file_path.stem,
                            document_type="docx",
                            heading_path=list(heading_path),
                            heading_level=heading_level,
                            section_id=f"s{section_counter}",
                            list_type=list_type,
                            list_level=list_level,
                            extraction_method="python-docx.paragraph",
                            extraction_warnings=[],
                            parser_version=PARSER_VERSION,
                        ),
                    )
                )

            elif isinstance(element, CT_Tbl):
                current_index = table_index
                table_index += 1

                table = Table(element, document)
                content = _table_text(table)

                if not content:
                    continue

                headers = [
                    cell.text.strip()
                    for cell in table.rows[0].cells
                ] if table.rows else []
                table_rows = [
                    [cell.text.strip() for cell in row.cells]
                    for row in table.rows[1:]
                ]
                merged_cells: list[str] = []
                table_cells = []
                vertical_starts: dict[int, int] = {}
                vertical_ends: dict[int, int] = {}
                for row_index, row in enumerate(table.rows):
                    for column_index, cell in enumerate(row.cells):
                        if not hasattr(cell, "_tc"):
                            continue
                        tr_pr = cell._tc
                        grid_span = tr_pr.tcPr.gridSpan if tr_pr.tcPr is not None else None
                        v_merge = tr_pr.tcPr.vMerge if tr_pr.tcPr is not None else None
                        if grid_span is not None:
                            merged_cells.append(
                                f"R{row_index + 1}C{column_index + 1}:"
                                f"R{row_index + 1}C{column_index + int(grid_span.val)}"
                            )
                        if v_merge is not None:
                            merge_type = getattr(v_merge, "val", None)
                            if merge_type == "restart":
                                vertical_starts[column_index] = row_index
                                vertical_ends[column_index] = row_index
                            elif column_index in vertical_starts:
                                vertical_ends[column_index] = row_index
                        table_cells.append({
                            "row": row_index,
                            "column": column_index,
                            "value": cell.text.strip(),
                        })
                for column_index, start_row in vertical_starts.items():
                    end_row = vertical_ends.get(column_index, start_row)
                    merged_cells.append(
                        f"R{start_row + 1}C{column_index + 1}:"
                        f"R{end_row + 1}C{column_index + 1}"
                    )
                table_id = f"docx-table-{table_index + 1}"
                table_data = TableData(
                    table_id=table_id,
                    title=None,
                    headers=headers,
                    rows=table_rows,
                    cells=table_cells,
                    merged_cells=sorted(set(merged_cells)),
                )

                blocks.append(
                    ExtractedBlock(
                        block_type="table",
                        content=content,
                        sequence=len(blocks),
                        source=SourceLocation(
                            filename=file_path.name,
                            file_type="docx",
                            table_index=current_index,
                        ),
                        metadata=BlockMetadata(
                            document_title=file_path.stem,
                            document_type="docx",
                            heading_path=list(heading_path),
                            section_id=f"s{section_counter}",
                            extraction_method="python-docx.table",
                            extraction_warnings=(
                                ["merged cells preserve DOCX merge metadata"]
                                if merged_cells else []
                            ),
                            parser_version=PARSER_VERSION,
                            table=table_data,
                        ),
                    )
                )

        if not blocks:
            raise DocumentParsingError("DOCX contains no extractable content.")

        return ParsedDocument(
            filename=file_path.name,
            file_type="docx",
            blocks=blocks,
            document_title=document.core_properties.title or file_path.stem,
            document_type="docx",
            parser_version=PARSER_VERSION,
            extraction_warnings=extraction_warnings,
        )

    except Exception as exc:
        if isinstance(exc, DocumentParsingError):
            raise

        raise DocumentParsingError(
            f"Unable to parse DOCX: {file_path.name}"
        ) from exc
