
import logging
import re
from pathlib import Path

import pymupdf

from app.ingestion.schemas import (
    ExtractedBlock,
    ParsedDocument,
    SourceLocation,
)

logger = logging.getLogger(__name__)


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

            total_pages = len(pdf)

            for page_index, page in enumerate(pdf):
                text = page.get_text("text").strip()

                if not text:
                    continue

                paragraphs = _split_into_paragraphs(text)

                for paragraph_index, paragraph in enumerate(paragraphs):
                    blocks.append(
                        ExtractedBlock(
                            block_type="text",
                            content=paragraph,
                            sequence=len(blocks),
                            source=SourceLocation(
                                filename=file_path.name,
                                file_type="pdf",
                                page_number=page_index + 1,
                                paragraph_index=paragraph_index,
                            ),
                        )
                    )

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
            )

    except DocumentParsingError:
        raise
    except Exception as exc:
        logger.exception("PDF parsing failed: filename=%s", file_path.name)
        raise DocumentParsingError(
            f"Unable to parse PDF: {file_path.name}"
        ) from exc
