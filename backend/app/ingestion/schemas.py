
from typing import Literal

from pydantic import BaseModel, Field


FileType = Literal["pdf", "docx", "xlsx"]
BlockType = Literal[
    "text",
    "paragraph",
    "heading",
    "list",
    "table",
    "caption",
    "figure_reference",
]


class SourceLocation(BaseModel):
    filename: str
    file_type: FileType

    # PDF location
    page_number: int | None = None

    # DOCX location
    paragraph_index: int | None = None
    table_index: int | None = None

    # Optional semantic section
    section: str | None = None

    # XLSX location
    workbook_name: str | None = None
    sheet_name: str | None = None
    cell_range: str | None = None
    cell_coordinates: list[str] | None = None

    # Exact extraction offsets and fallback offsets
    start_offset: int | None = Field(default=None, ge=0)
    end_offset: int | None = Field(default=None, ge=0)
    bbox: list[float] | None = None


class TableCell(BaseModel):
    row: int = Field(ge=0)
    column: int = Field(ge=0)
    value: str
    coordinate: str | None = None
    formula: str | None = None


class TableData(BaseModel):
    table_id: str
    title: str | None = None
    caption: str | None = None
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    cells: list[TableCell] = Field(default_factory=list)
    merged_cells: list[str] = Field(default_factory=list)
    sheet_name: str | None = None
    cell_range: str | None = None


class BlockMetadata(BaseModel):
    document_title: str | None = None
    document_type: str | None = None
    heading_path: list[str] = Field(default_factory=list)
    heading_level: int | None = Field(default=None, ge=1, le=9)
    section_id: str | None = None
    list_type: Literal["ordered", "unordered"] | None = None
    list_level: int | None = Field(default=None, ge=1)
    extraction_method: str
    extraction_warnings: list[str] = Field(default_factory=list)
    parser_version: str
    table: TableData | None = None


class ExtractedBlock(BaseModel):
    block_type: BlockType
    content: str
    source: SourceLocation
    sequence: int = Field(ge=0)
    metadata: BlockMetadata


class ParsedDocument(BaseModel):
    filename: str
    file_type: FileType
    blocks: list[ExtractedBlock] = Field(default_factory=list)
    total_pages: int | None = None
    total_sheets: int | None = None
    document_title: str | None = None
    document_type: str | None = None
    parser_version: str = "unknown"
    extraction_warnings: list[str] = Field(default_factory=list)
