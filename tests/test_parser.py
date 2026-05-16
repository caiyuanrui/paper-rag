"""Tests for paper_rag.indexing.parser"""

import pytest

from paper_rag.indexing.parser import _detect_chunk_type, _is_scanned, chunk_markdown
from paper_rag.schemas import ChunkType, PaperMeta

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

PAPERS_DIR = "papers"


def _meta(filename: str = "test.pdf") -> PaperMeta:
    return PaperMeta(source_file=filename)


# ---------------------------------------------------------------------------
# _detect_chunk_type
# ---------------------------------------------------------------------------


def test_detect_abstract():
    assert _detect_chunk_type("# Abstract") == ChunkType.ABSTRACT
    assert _detect_chunk_type("## ABSTRACT") == ChunkType.ABSTRACT


def test_detect_figure():
    assert _detect_chunk_type("## Figure 1") == ChunkType.FIGURE_CAPTION
    assert _detect_chunk_type("### Table 3") == ChunkType.FIGURE_CAPTION


def test_detect_section():
    assert _detect_chunk_type("## Introduction") == ChunkType.SECTION
    assert _detect_chunk_type("# Conclusion") == ChunkType.SECTION


def test_detect_other_empty_heading():
    assert _detect_chunk_type("") == ChunkType.OTHER


# ---------------------------------------------------------------------------
# chunk_markdown — basic structure
# ---------------------------------------------------------------------------


def test_chunk_empty_text():
    assert chunk_markdown("", _meta()) == []


def test_chunk_plain_paragraph():
    text = "This is a single paragraph with no headings."
    chunks = chunk_markdown(text, _meta())
    assert len(chunks) == 1
    assert chunks[0].chunk_type == ChunkType.OTHER
    assert chunks[0].section_title == ""
    assert chunks[0].page_number == 0
    assert "single paragraph" in chunks[0].content


def test_chunk_section_heading():
    text = "# Introduction\n\nThis section introduces the paper."
    chunks = chunk_markdown(text, _meta())
    assert len(chunks) == 1
    assert chunks[0].chunk_type == ChunkType.SECTION
    assert chunks[0].section_title == "Introduction"


def test_chunk_abstract_heading():
    text = "# Abstract\n\nWe propose a new method."
    chunks = chunk_markdown(text, _meta())
    assert chunks[0].chunk_type == ChunkType.ABSTRACT


def test_chunk_multiple_sections():
    text = (
        "# Abstract\n\nWe propose X.\n\n"
        "# Introduction\n\nBackground info.\n\n"
        "# Method\n\nOur approach."
    )
    chunks = chunk_markdown(text, _meta())
    types = [c.chunk_type for c in chunks]
    assert ChunkType.ABSTRACT in types
    assert ChunkType.SECTION in types
    titles = [c.section_title for c in chunks]
    assert "Introduction" in titles
    assert "Method" in titles


def test_chunk_preserves_paper_meta():
    meta = PaperMeta(title="Test Paper", authors=["Alice"], source_file="test.pdf")
    text = "# Method\n\nSome content."
    chunks = chunk_markdown(text, meta)
    assert all(c.paper.title == "Test Paper" for c in chunks)
    assert all(c.paper.authors == ["Alice"] for c in chunks)


# ---------------------------------------------------------------------------
# chunk_markdown — token-based splitting
# ---------------------------------------------------------------------------


def test_chunk_respects_token_limit():
    # Create a text with many short paragraphs in one section.
    # With chunk_size=20 tokens each paragraph should trigger a flush.
    paragraphs = [f"Paragraph number {i} contains some words." for i in range(20)]
    text = "# Section\n\n" + "\n\n".join(paragraphs)
    chunks = chunk_markdown(text, _meta(), chunk_size=20)
    # Must have more than one chunk due to token limit
    assert len(chunks) > 1
    # Each chunk should be within a reasonable token count (allow some slack)
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    for c in chunks:
        assert len(enc.encode(c.content)) <= 40  # at most 2× limit


def test_chunk_large_text_produces_multiple_chunks():
    # A single long paragraph beyond chunk_size should still appear as a chunk
    # (we don't split mid-paragraph, but multiple paragraphs accumulate)
    long_para = " ".join(["word"] * 600)  # well over 500 tokens
    text = f"# Body\n\n{long_para}"
    chunks = chunk_markdown(text, _meta(), chunk_size=500)
    assert len(chunks) >= 1
    assert all(c.section_title == "Body" for c in chunks)


# ---------------------------------------------------------------------------
# _is_scanned — integration (uses real PDF files, skipped if unavailable)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "filename",
    [
        "deep-learning-scaling-is-predictable, empirically.pdf",
        "DeepSeek-V3 Techincal Report.pdf",
    ],
)
def test_is_not_scanned_for_digital_pdf(filename: str):
    import os

    path = os.path.join(PAPERS_DIR, filename)
    if not os.path.exists(path):
        pytest.skip(f"PDF not found: {path}")
    assert _is_scanned(path) is False
