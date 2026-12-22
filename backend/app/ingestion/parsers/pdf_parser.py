
import logging
import re
from pathlib import Path

import pymupdf

from app.ingestion.schemas import (
    BlockMetadata,
    ExtractedBlock,
    ParsedDocument,
    SourceLocation,
    TableData,
)

logger = logging.getLogger(__name__)

PARSER_VERSION = "pdf-pymupdf-structural-v1"

class DocumentParsingError(Exception):
    """Raised when a document cannot be parsed."""



def _split_into_paragraphs(text: str) -> list[str]:
    """Split extracted PDF text into meaningful paragraph blocks."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")

    paragraphs: list[str] = []
    current: list[str] = []

    for raw_line in normalized.split("\n"):
        line = re.sub(r"[ \t]+", " ", raw_line).strip()

        if not line:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue

        # Start a new block for requirement IDs.
        if re.match(r"^R-\d{3}\b", line):
            if current:
                paragraphs.append(" ".join(current))
                current = []

        current.append(line)

    if current:
        paragraphs.append(" ".join(current))

    return paragraphs


def _line_text(line: dict) -> str:
    return " ".join(
        span["text"].strip()
        for span in line.get("spans", [])
        if span.get("text", "").strip()
    ).strip()


def _block_text(block: dict) -> str:
    return "\n".join(
        line_text
        for line in block.get("lines", [])
        if (line_text := _line_text(line))
    ).strip()


def _heading(span: dict) -> tuple[bool, int | None]:
    size = float(span.get("size", 0))
    bold = bool(span.get("flags", 0) & 16)
    if size >= 18:
        level = 1
    elif size >= 15:
        level = 2
    elif size >= 13:
        level = 3
    else:
        level = None
    return bool(level or bold and size >= 11), level


def _ordered_text_blocks(page, page_index: int) -> list[tuple[list[dict], tuple[float, float, float, float]]]:
    data = page.get_text("dict")
    blocks = [block for block in data.get("blocks", []) if block.get("type") == 0]
    if len(blocks) < 4:
        return [(blocks, tuple(blocks[0]["bbox"]))] if blocks else []

    midpoint = float(page.rect.width) / 2
    left = [block for block in blocks if (block["bbox"][0] + block["bbox"][2]) / 2 < midpoint]
    right = [block for block in blocks if (block["bbox"][0] + block["bbox"][2]) / 2 >= midpoint]
    if len(left) >= 2 and len(right) >= 2:
        blocks = sorted(left, key=lambda b: (b["bbox"][1], b["bbox"][0])) + sorted(
            right, key=lambda b: (b["bbox"][1], b["bbox"][0])
        )
    else:
        blocks = sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))
    return [(blocks, tuple(blocks[0]["bbox"]))] if blocks else []


def parse_pdf(file_path: Path) -> ParsedDocument:
    file_path = Path(file_path)

    if not file_path.is_file():
        raise DocumentParsingError("PDF file does not exist.")

    blocks: list[ExtractedBlock] = []
    extraction_warnings: list[str] = []
    heading_path: list[str] = []
    section_counter = 0

    try:
        with pymupdf.open(file_path) as pdf:
            if pdf.is_encrypted:
                raise DocumentParsingError(
                    "Password-protected PDFs are not supported."
                )

            total_pages = len(pdf)

            for page_index, page in enumerate(pdf):
                page_text = page.get_text("text").strip()
                if not page_text:
                    extraction_warnings.append(
                        f"Page {page_index + 1}: no extractable text; scanned-PDF OCR fallback was not applied"
                    )
                    continue

                table_rects = []
                table_blocks = []
                try:
                    for table_index, table in enumerate(page.find_tables().tables):
                        rect = tuple(table.bbox)
                        table_rects.append(rect)
                        extracted = table.extract()
                        if not extracted:
                            continue
                        headers = [str(value).strip() if value is not None else "" for value in extracted[0]]
                        rows = [
                            [str(value).strip() if value is not None else "" for value in row]
                            for row in extracted[1:]
                        ]
                        table_id = f"pdf-p{page_index + 1}-t{table_index + 1}"
                        table_cells = [
                            {"row": row_index, "column": column_index, "value": value}
                            for row_index, row in enumerate(extracted)
                            for column_index, value in enumerate(row)
                            if value is not None
                        ]
                        lines = [" | ".join(headers)]
                        lines.extend(" | ".join(row) for row in rows)
                        table_data = TableData(
                            table_id=table_id,
                            headers=headers,
                            rows=rows,
                            cells=table_cells,
                        )
                        table_blocks.append((rect, ExtractedBlock(
                            block_type="table",
                            content="\n".join(lines),
                            sequence=len(blocks),
                            source=SourceLocation(
                                filename=file_path.name,
                                file_type="pdf",
                                page_number=page_index + 1,
                                bbox=list(rect),
                            ),
                            metadata=BlockMetadata(
                                heading_path=list(heading_path),
                                section_id=f"p{page_index + 1}-s{section_counter}",
                                extraction_method="pymupdf.find_tables",
                                extraction_warnings=[],
                                parser_version=PARSER_VERSION,
                                table=table_data,
                            ),
                        )))
                except Exception as exc:
                    extraction_warnings.append(
                        f"Page {page_index + 1}: table detection unavailable ({type(exc).__name__})"
                    )

                data = page.get_text("dict")
                text_blocks = [
                    block for block in data.get("blocks", [])
                    if block.get("type") == 0
                ]

                midpoint = float(page.rect.width) / 2
                left = [
                    block for block in text_blocks
                    if (block["bbox"][0] + block["bbox"][2]) / 2 < midpoint
                ]
                right = [
                    block for block in text_blocks
                    if (block["bbox"][0] + block["bbox"][2]) / 2 >= midpoint
                ]
                if len(left) >= 2 and len(right) >= 2:
                    text_blocks = sorted(left, key=lambda b: (b["bbox"][1], b["bbox"][0])) + sorted(
                        right, key=lambda b: (b["bbox"][1], b["bbox"][0])
                    )
                else:
                    text_blocks = sorted(text_blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))

                positioned = list(table_blocks)
                for block in text_blocks:
                    rect = tuple(block["bbox"])
                    if any(
                        rect[1] >= table_rect[1] - 2 and rect[3] <= table_rect[3] + 2
                        and rect[0] >= table_rect[0] - 2 and rect[2] <= table_rect[2] + 2
                        for table_rect in table_rects
                    ):
                        continue
                    positioned.append((rect, block))
                positioned.sort(key=lambda item: (item[0][1], item[0][0]))

                paragraph_index = 0
                for rect, item in positioned:
                    if isinstance(item, ExtractedBlock):
                        item.sequence = len(blocks)
                        blocks.append(item)
                        continue

                    text = _block_text(item)
                    if not text:
                        continue

                    spans = [
                        span
                        for line in item.get("lines", [])
                        for span in line.get("spans", [])
                        if span.get("text", "").strip()
                    ]
                    is_heading = False
                    heading_level = None
                    if spans:
                        is_heading, heading_level = _heading(spans[0])

                    ordered_lines = [_line_text(line) for line in item.get("lines", [])]
                    ordered_lines = [line for line in ordered_lines if line]
                    first_line = ordered_lines[0] if ordered_lines else text
                    list_match = re.match(r"^\s*(?:[•●▪◦·]|[-*])\s+(.+)$", text)
                    numbered_match = re.match(r"^\s*(\d+[.)]|[A-Za-z][.)])\s+(.+)$", text)

                    if is_heading:
                        block_type = "heading"
                        if heading_level:
                            if len(heading_path) >= heading_level:
                                heading_path = heading_path[:heading_level - 1]
                            heading_path.append(first_line)
                            section_counter += 1
                    elif re.search(r"\b(figure|fig\.|table)\b.*\b(?:below|above|caption)\b|^(?:figure|fig\.)\s*\d",
                                   text, re.I):
                        block_type = "caption"
                    elif list_match or numbered_match:
                        block_type = "list"
                    else:
                        block_type = "text"

                    metadata = BlockMetadata(
                        heading_path=list(heading_path),
                        heading_level=heading_level if block_type == "heading" else None,
                        section_id=f"p{page_index + 1}-s{section_counter}",
                        list_type=(
                            "ordered" if numbered_match else "unordered"
                            if list_match else None
                        ),
                        list_level=1 if block_type == "list" else None,
                        extraction_method="pymupdf.text_dict",
                        extraction_warnings=[],
                        parser_version=PARSER_VERSION,
                    )
                    blocks.append(ExtractedBlock(
                        block_type=block_type,
                        content=text,
                        sequence=len(blocks),
                        source=SourceLocation(
                            filename=file_path.name,
                            file_type="pdf",
                            page_number=page_index + 1,
                            paragraph_index=paragraph_index,
                            bbox=list(rect),
                        ),
                        metadata=metadata,
                    ))
                    paragraph_index += 1

            if not blocks:
                raise DocumentParsingError(
                    "PDF contains no extractable text."
                )

            logger.info(
                "PDF parsing completed: filename=%s pages=%d blocks=%d",
                file_path.name,
                total_pages,
                len(blocks),
            )

            return ParsedDocument(
                filename=file_path.name,
                file_type="pdf",
                blocks=blocks,
                total_pages=total_pages,
                document_title=file_path.stem,
                document_type="pdf",
                parser_version=PARSER_VERSION,
                extraction_warnings=extraction_warnings,
            )

    except DocumentParsingError:
        raise
    except Exception as exc:
        logger.exception("PDF parsing failed: filename=%s", file_path.name)
        raise DocumentParsingError(
            f"Unable to parse PDF: {file_path.name}"
        ) from exc
