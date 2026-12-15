
from pathlib import Path

from docx import Document as WordDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.ingestion.parsers.pdf_parser import DocumentParsingError
from app.ingestion.schemas import (
    ExtractedBlock,
    ParsedDocument,
    SourceLocation,
)


def parse_docx(file_path: Path) -> ParsedDocument:
    file_path = Path(file_path)

    if not file_path.is_file():
        raise DocumentParsingError("DOCX file does not exist.")

    try:
        document = WordDocument(file_path)
        blocks = []

        paragraph_index = 0
        table_index = 0

        for element in document.element.body.iterchildren():

            if isinstance(element, CT_P):
                current_index = paragraph_index
                paragraph_index += 1

                paragraph = Paragraph(element, document)
                content = paragraph.text.strip()

                if not content:
                    continue

                blocks.append(
                    ExtractedBlock(
                        block_type="text",
                        content=content,
                        sequence=len(blocks),
                        source=SourceLocation(
                            filename=file_path.name,
                            file_type="docx",
                            paragraph_index=current_index,
                        ),
                    )
                )

            elif isinstance(element, CT_Tbl):
                current_index = table_index
                table_index += 1

                table = Table(element, document)

                rows = [
                    " | ".join(
                        cell.text.strip()
                        for cell in row.cells
                    )
                    for row in table.rows
                ]

                content = "\n".join(rows).strip()

                if not content:
                    continue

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
                    )
                )

        return ParsedDocument(
            filename=file_path.name,
            file_type="docx",
            blocks=blocks,
        )

    except Exception as exc:
        if isinstance(exc, DocumentParsingError):
            raise

        raise DocumentParsingError(
            f"Unable to parse DOCX: {file_path.name}"
        ) from exc
