"""PDF parsing: PyMuPDF4LLM for digital PDFs, Docling for scanned/complex ones."""

import re
from pathlib import Path
from typing import Literal

import fitz  # PyMuPDF
import pymupdf4llm
import tiktoken
from docling.document_converter import DocumentConverter

from paper_rag.schemas import ChunkType, PaperChunk, PaperMeta


def _is_scanned(pdf_path: str) -> bool:
    """Heuristic: if most pages have no extractable text, it's likely scanned."""
    doc = fitz.open(pdf_path)
    text_pages = sum(1 for page in doc if len(page.get_text().strip()) > 50)  # type: ignore
    return text_pages < len(doc) * 0.3


def parse_with_pymupdf(pdf_path: str) -> str:
    chunks = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)  # type: ignore
    parts = []
    for chunk in chunks:
        page = chunk["metadata"]["page_number"]  # already 1-indexed
        parts.append(f"<!-- page {page} -->\n{chunk['text']}")
    return "\n\n".join(parts)


def parse_with_docling(pdf_path: str) -> str:
    converter = DocumentConverter()
    result = converter.convert(pdf_path)
    return result.document.export_to_markdown()


def parse_pdf(
    pdf_path: str, parser: Literal["pymupdf", "docling", "auto"] = "auto"
) -> str:
    """Auto-select parser based on PDF type."""
    if parser == "auto" and _is_scanned(pdf_path) or parser == "docling":
        return parse_with_docling(pdf_path)
    return parse_with_pymupdf(pdf_path)


def _count_tokens(text: str, encoding: tiktoken.Encoding) -> int:
    return len(encoding.encode(text))


def _detect_chunk_type(heading: str) -> ChunkType:
    h = heading.lower()
    if "abstract" in h:
        return ChunkType.ABSTRACT
    if any(w in h for w in ("fig", "figure", "table")):
        return ChunkType.FIGURE_CAPTION
    if heading:
        return ChunkType.SECTION
    return ChunkType.OTHER


def chunk_markdown(
    text: str, meta: PaperMeta, chunk_size: int = 500, encoding: str = "cl100k_base"
) -> list[PaperChunk]:
    """Split markdown into token-bounded chunks, respecting section headings."""
    enc = tiktoken.get_encoding(encoding)
    chunks: list[PaperChunk] = []

    # Split on markdown headings
    sections = re.split(r"(?m)^(#{1,3} .+)$", text)

    current_heading = ""
    current_page = 0
    buffer: list[str] = []
    buffer_tokens = 0

    def flush(heading: str, page: int) -> None:
        content = " ".join(buffer).strip()
        if content:
            chunks.append(
                PaperChunk(
                    content=content,
                    chunk_type=_detect_chunk_type(heading),
                    section_title=heading.lstrip("#").strip(),
                    page_number=page,
                    paper=meta,
                )
            )
        buffer.clear()

    for part in sections:
        if re.match(r"^#{1,3} ", part):
            flush(current_heading, current_page)
            current_heading = part
            buffer_tokens = 0
            continue

        # Detect page markers inserted by pymupdf4llm (e.g. "<!-- page 3 -->")
        page_match = re.search(r"<!--\s*page\s+(\d+)\s*-->", part)
        if page_match:
            current_page = int(page_match.group(1))

        # Split by paragraphs and accumulate into token-bounded chunks
        paragraphs = [p.strip() for p in part.split("\n\n") if p.strip()]
        for para in paragraphs:
            para_tokens = _count_tokens(para, enc)
            if buffer_tokens + para_tokens > chunk_size and buffer:
                flush(current_heading, current_page)
                buffer_tokens = 0
            buffer.append(para)
            buffer_tokens += para_tokens

    flush(current_heading, current_page)
    return chunks


# ---------------------------------------------------------------------------
# Hierarchical chunking
# ---------------------------------------------------------------------------


def _split_into_children(
    content: str,
    meta: PaperMeta,
    heading: str,
    page: int,
    child_size: int,
    enc: tiktoken.Encoding,
) -> list[PaperChunk]:
    """Break a parent chunk's content into smaller child chunks by sentence."""
    sentences = re.split(r"(?<=[.!?])\s+", content)
    children: list[PaperChunk] = []
    buffer: list[str] = []
    buffer_tokens = 0

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        s_tokens = _count_tokens(sentence, enc)
        if buffer_tokens + s_tokens > child_size and buffer:
            children.append(
                PaperChunk(
                    content=" ".join(buffer),
                    chunk_type=_detect_chunk_type(heading),
                    section_title=heading.lstrip("#").strip(),
                    page_number=page,
                    paper=meta,
                )
            )
            buffer.clear()
            buffer_tokens = 0
        buffer.append(sentence)
        buffer_tokens += s_tokens

    if buffer:
        children.append(
            PaperChunk(
                content=" ".join(buffer),
                chunk_type=_detect_chunk_type(heading),
                section_title=heading.lstrip("#").strip(),
                page_number=page,
                paper=meta,
            )
        )
    return children


def chunk_markdown_hierarchical(
    text: str,
    meta: PaperMeta,
    parent_size: int = 1000,
    child_size: int = 200,
    encoding: str = "cl100k_base",
) -> list[tuple[PaperChunk, list[PaperChunk]]]:
    """Split markdown into (parent_chunk, [child_chunks]) pairs.

    Children are token-bounded subsets of their parent used for precise vector
    matching. Parents provide fuller context passed to the generation step.
    """
    enc = tiktoken.get_encoding(encoding)
    pairs: list[tuple[PaperChunk, list[PaperChunk]]] = []

    sections = re.split(r"(?m)^(#{1,3} .+)$", text)
    current_heading = ""
    current_page = 0
    buffer: list[str] = []
    buffer_tokens = 0

    def flush(heading: str, page: int) -> None:
        content = " ".join(buffer).strip()
        if not content:
            return
        parent = PaperChunk(
            content=content,
            chunk_type=_detect_chunk_type(heading),
            section_title=heading.lstrip("#").strip(),
            page_number=page,
            paper=meta,
        )
        children = _split_into_children(content, meta, heading, page, child_size, enc)
        pairs.append((parent, children))
        buffer.clear()

    for part in sections:
        if re.match(r"^#{1,3} ", part):
            flush(current_heading, current_page)
            current_heading = part
            buffer_tokens = 0
            continue

        page_match = re.search(r"<!--\s*page\s+(\d+)\s*-->", part)
        if page_match:
            current_page = int(page_match.group(1))

        for para in [p.strip() for p in part.split("\n\n") if p.strip()]:
            para_tokens = _count_tokens(para, enc)
            if buffer_tokens + para_tokens > parent_size and buffer:
                flush(current_heading, current_page)
                buffer_tokens = 0
            buffer.append(para)
            buffer_tokens += para_tokens

    flush(current_heading, current_page)
    return pairs


# ---------------------------------------------------------------------------
# Batch helpers used by scripts/
# ---------------------------------------------------------------------------


def convert_with_docling(pdf_path: str, output_dir: str) -> None:
    md = parse_with_docling(pdf_path)
    out = Path(output_dir) / (Path(pdf_path).stem + ".md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")


def batch_convert(convert_fn, input_dir: str, output_dir: str) -> None:
    for pdf in Path(input_dir).glob("*.pdf"):
        print(f"Converting {pdf.name}…")
        convert_fn(str(pdf), output_dir)
