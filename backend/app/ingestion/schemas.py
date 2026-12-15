
from typing import Literal

from pydantic import BaseModel, Field


FileType = Literal["pdf", "docx", "xlsx"]
BlockType = Literal["text", "table"]


class SourceLocation(BaseModel):
    filename: str
    file_type: FileType
    page_number: int | None = None
    section: str | None = None
    sheet_name: str | None = None
    cell_range: str | None = None


class ExtractedBlock(BaseModel):
    block_type: BlockType
    content: str
    source: SourceLocation
    sequence: int = Field(ge=0)


class ParsedDocument(BaseModel):
    filename: str
    file_type: FileType
    blocks: list[ExtractedBlock] = Field(default_factory=list)
    total_pages: int | None = None
    total_sheets: int | None = None
