from paper_rag.schemas import PaperMeta, PaperChunk, ChunkType


def test_paper_chunk_basic():
    meta = PaperMeta(title="GRPO Paper", source_file="grpo.pdf")
    chunk = PaperChunk(
        content="We propose GRPO...",
        chunk_type=ChunkType.ABSTRACT,
        section_title="Abstract",
        page_number=1,
        paper=meta,
    )
    assert chunk.paper.title == "GRPO Paper"
    assert chunk.chunk_type == ChunkType.ABSTRACT


def test_chunk_default():
    meta = PaperMeta(source_file="test.pdf")
    chunk = PaperChunk(content="hello", chunk_type=ChunkType.OTHER, paper=meta)
    assert chunk.section_title == ""
    assert chunk.page_number == 0
    assert chunk.paper.title == ""
    assert chunk.paper.authors == []


def test_invalid_chunk_type():
    meta = PaperMeta(source_file="test.pdf")
    import pytest

    with pytest.raises(Exception):
        PaperChunk(content="x", chunk_type="nonsense", paper=meta)  # type: ignore


def test_roundtrip_json():
    meta = PaperMeta(title="Test", authors=["Alice"], source_file="t.pdf")
    chunk = PaperChunk(
        content="hello",
        chunk_type=ChunkType.SECTION,
        section_title="Intro",
        page_number=3,
        paper=meta,
    )
    json_str = chunk.model_dump_json()
    restored = PaperChunk.model_validate_json(json_str)
    assert restored == chunk
