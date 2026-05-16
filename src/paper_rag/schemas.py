from enum import Enum

from pydantic import BaseModel, Field


class ChunkType(str, Enum):
    ABSTRACT = "abstract"
    SECTION = "section"
    FIGURE_CAPTION = "figure_caption"
    TABLE = "table"
    OTHER = "other"


class PaperMeta(BaseModel):
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    source_file: str


class PaperChunk(BaseModel):
    content: str
    chunk_type: ChunkType
    section_title: str = ""
    page_number: int = 0
    paper: PaperMeta
