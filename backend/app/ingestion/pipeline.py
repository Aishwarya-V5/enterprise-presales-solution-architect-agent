
"""Dispatch supported document files to their format-specific parsers."""

from pathlib import Path
from typing import Callable

from app.ingestion.parsers.pdf_parser import (
    DocumentParsingError,
    parse_pdf,
)
from app.ingestion.parsers.docx_parser import parse_docx
from app.ingestion.parsers.xlsx_parser import parse_xlsx
from app.ingestion.schemas import ParsedDocument


Parser = Callable[[Path], ParsedDocument]


SUPPORTED_PARSERS: dict[str, Parser] = {
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".xlsx": parse_xlsx,
}


def parse_document(file_path: Path) -> ParsedDocument:
    """Parse a supported document using its registered parser.

    This function is responsible only for parser selection and dispatch.
    Chunking, metadata enrichment, embedding, and persistence belong
    to their respective pipeline stages.
    """
    path = Path(file_path)

    if not path.exists():
        raise DocumentParsingError("Document does not exist.")

    if not path.is_file():
        raise DocumentParsingError("Document path is not a file.")

    suffix = path.suffix.lower()
    parser = SUPPORTED_PARSERS.get(suffix)

    if parser is None:
        raise DocumentParsingError(
            f"Unsupported document format: {suffix or '<no extension>'}"
        )

    try:
        parsed_document = parser(path)
    except DocumentParsingError:
        raise
    except Exception as exc:
        raise DocumentParsingError(
            f"Failed to parse {suffix} document."
        ) from exc

    if not isinstance(parsed_document, ParsedDocument):
        raise DocumentParsingError(
            f"The {suffix} parser returned an invalid document result."
        )

    return parsed_document
