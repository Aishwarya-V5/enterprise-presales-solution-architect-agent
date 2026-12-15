
from pathlib import Path

from app.ingestion.parsers.pdf_parser import (
    DocumentParsingError,
    parse_pdf,
)
from app.ingestion.parsers.docx_parser import parse_docx
from app.ingestion.parsers.xlsx_parser import parse_xlsx
from app.ingestion.schemas import ParsedDocument


SUPPORTED_PARSERS = {
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".xlsx": parse_xlsx,
}


def parse_document(file_path: Path) -> ParsedDocument:
    """Select and execute the parser based on the file extension."""

    file_path = Path(file_path)

    if not file_path.is_file():
        raise DocumentParsingError("Document does not exist.")

    parser = SUPPORTED_PARSERS.get(file_path.suffix.lower())

    if parser is None:
        raise DocumentParsingError(
            f"Unsupported document format: {file_path.suffix}"
        )

    return parser(file_path)
