
from pathlib import Path

import pymupdf

from app.ingestion.schemas import (
    ExtractedBlock,
    ParsedDocument,
    SourceLocation,
)


class DocumentParsingError(Exception):
    """Raised when a document cannot be parsed."""


def parse_pdf(file_path: Path) -> ParsedDocument:
    file_path = Path(file_path)

    if not file_path.is_file():
        raise DocumentParsingError("PDF file does not exist.")

    blocks: list[ExtractedBlock] = []

    try:
        with pymupdf.open(file_path) as pdf:
            if pdf.is_encrypted:
                raise DocumentParsingError(
                    "Password-protected PDFs are not supported."
                )

            for page_index, page in enumerate(pdf):
                text = page.get_text("text").strip()

                if not text:
                    continue

                blocks.append(
                    ExtractedBlock(
                        block_type="text",
                        content=text,
                        sequence=len(blocks),
                        source=SourceLocation(
                            filename=file_path.name,
                            file_type="pdf",
                            page_number=page_index + 1,
                        ),
                    )
                )

            return ParsedDocument(
                filename=file_path.name,
                file_type="pdf",
                blocks=blocks,
                total_pages=len(pdf),
            )

    except DocumentParsingError:
        raise
    except Exception as exc:
        raise DocumentParsingError(
            f"Unable to parse PDF: {file_path.name}"
        ) from exc
