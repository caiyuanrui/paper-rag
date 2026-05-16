"""Tests for paper_rag.indexing.indexer"""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from paper_rag.indexing.indexer import Indexer, _chunk_metadata
from paper_rag.schemas import ChunkType, PaperChunk, PaperMeta

PAPERS_DIR = "papers"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class FakeEF:
    is_legacy = False

    def name(self) -> str:
        return "fake-ef"

    def __call__(self, input: list[str]) -> list[list[float]]:
        return [[0.0] * 128 for _ in input]


def _fake_openai():
    """Mock OpenAI client whose chat completions return a canned summary."""
    msg = MagicMock()
    msg.content = "This is a fake paper summary."
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    client = MagicMock()
    client.chat.completions.create.return_value = resp
    return client


@pytest.fixture()
def indexer(tmp_path: Path) -> Indexer:
    """Isolated Indexer per test: real PersistentClient in a temp dir, no OpenAI."""
    cfg = MagicMock()
    cfg.api_key = "fake-key"
    cfg.embed_model = "fake-model"
    cfg.chat_model = "gpt-test"
    cfg.chroma_path = str(tmp_path / "chroma")
    cfg.collection_name = "test_chunks"
    cfg.parent_chunk_size = 1000
    cfg.child_chunk_size = 200

    with (
        patch("paper_rag.indexing.indexer.get_config", return_value=cfg),
        patch("paper_rag.indexing.indexer.OpenAIEmbeddingFunction", return_value=FakeEF()),
        patch("paper_rag.indexing.indexer.OpenAI", return_value=_fake_openai()),
    ):
        yield Indexer()


def _fake_pairs(
    source_file: str, n_parents: int = 3, n_children: int = 2
) -> list[tuple[PaperChunk, list[PaperChunk]]]:
    meta = PaperMeta(title="Fake Paper", authors=["Alice"], source_file=source_file)
    pairs = []
    for p in range(n_parents):
        parent = PaperChunk(
            content=f"Parent chunk {p} with enough content.",
            chunk_type=ChunkType.SECTION,
            section_title="Introduction",
            page_number=p,
            paper=meta,
        )
        children = [
            PaperChunk(
                content=f"Child {p}.{c} sentence content.",
                chunk_type=ChunkType.SECTION,
                section_title="Introduction",
                page_number=p,
                paper=meta,
            )
            for c in range(n_children)
        ]
        pairs.append((parent, children))
    return pairs


# ---------------------------------------------------------------------------
# _chunk_metadata
# ---------------------------------------------------------------------------


def test_chunk_metadata_fields():
    meta = PaperMeta(title="Paper A", authors=["Bob", "Carol"], source_file="a.pdf")
    chunk = PaperChunk(
        content="text",
        chunk_type=ChunkType.ABSTRACT,
        section_title="Abstract",
        page_number=1,
        paper=meta,
    )
    md = _chunk_metadata(chunk)
    assert md["source_file"] == "a.pdf"
    assert md["title"] == "Paper A"
    assert md["authors"] == "Bob, Carol"
    assert md["chunk_type"] == "abstract"
    assert md["section_title"] == "Abstract"
    assert md["page_number"] == 1


def test_chunk_metadata_empty_authors():
    meta = PaperMeta(source_file="b.pdf")
    chunk = PaperChunk(content="x", chunk_type=ChunkType.OTHER, paper=meta)
    md = _chunk_metadata(chunk)
    assert md["authors"] == ""


# ---------------------------------------------------------------------------
# Indexer ID helpers
# ---------------------------------------------------------------------------


def test_parent_id_format(indexer: Indexer):
    assert indexer._parent_id("papers/foo.pdf", 0) == "foo_p0000"
    assert indexer._parent_id("papers/foo.pdf", 42) == "foo_p0042"


def test_child_id_format(indexer: Indexer):
    assert indexer._child_id("foo.pdf", 0, 0) == "foo_p0000_c0000"
    assert indexer._child_id("foo.pdf", 3, 7) == "foo_p0003_c0007"


# ---------------------------------------------------------------------------
# Indexer.index_file
# ---------------------------------------------------------------------------


def test_index_file_returns_parent_count(indexer: Indexer):
    pairs = _fake_pairs("paper.pdf", n_parents=4, n_children=2)
    with patch("paper_rag.indexing.indexer.parse_pdf", return_value=""), patch(
        "paper_rag.indexing.indexer.chunk_markdown_hierarchical", return_value=pairs
    ):
        count = indexer.index_file("paper.pdf")
    assert count == 4


def test_index_file_empty_returns_zero(indexer: Indexer):
    with patch("paper_rag.indexing.indexer.parse_pdf", return_value=""), patch(
        "paper_rag.indexing.indexer.chunk_markdown_hierarchical", return_value=[]
    ):
        assert indexer.index_file("empty.pdf") == 0


def test_index_file_stores_parents_and_children(indexer: Indexer):
    pairs = _fake_pairs("paper.pdf", n_parents=2, n_children=3)
    with patch("paper_rag.indexing.indexer.parse_pdf", return_value=""), patch(
        "paper_rag.indexing.indexer.chunk_markdown_hierarchical", return_value=pairs
    ):
        indexer.index_file("paper.pdf")

    parents = indexer._parent_collection.get(include=["documents"])
    children = indexer._collection.get(include=["documents"])
    assert len(parents["documents"]) == 2
    assert len(children["documents"]) == 6  # 2 parents × 3 children


def test_index_file_stores_summary(indexer: Indexer):
    pairs = _fake_pairs("paper.pdf", n_parents=2, n_children=2)
    with patch("paper_rag.indexing.indexer.parse_pdf", return_value=""), patch(
        "paper_rag.indexing.indexer.chunk_markdown_hierarchical", return_value=pairs
    ):
        indexer.index_file("paper.pdf")

    result = indexer._summary_collection.get(include=["documents"])
    assert len(result["documents"]) == 1
    assert result["documents"][0] == "This is a fake paper summary."


def test_child_metadata_has_parent_id(indexer: Indexer):
    pairs = _fake_pairs("paper.pdf", n_parents=1, n_children=2)
    with patch("paper_rag.indexing.indexer.parse_pdf", return_value=""), patch(
        "paper_rag.indexing.indexer.chunk_markdown_hierarchical", return_value=pairs
    ):
        indexer.index_file("paper.pdf")

    children = indexer._collection.get(include=["metadatas"])
    for m in children["metadatas"]:
        assert "parent_id" in m
        assert m["parent_id"].startswith("paper_p")


# ---------------------------------------------------------------------------
# Indexer.list_papers
# ---------------------------------------------------------------------------


def test_list_papers_empty(indexer: Indexer):
    assert indexer.list_papers() == []


def test_list_papers_after_indexing(indexer: Indexer):
    for filename in ("alpha.pdf", "beta.pdf"):
        pairs = _fake_pairs(filename, n_parents=2)
        with patch("paper_rag.indexing.indexer.parse_pdf", return_value=""), patch(
            "paper_rag.indexing.indexer.chunk_markdown_hierarchical", return_value=pairs
        ):
            indexer.index_file(filename)

    assert sorted(indexer.list_papers()) == ["alpha.pdf", "beta.pdf"]


def test_list_papers_deduplicates(indexer: Indexer):
    pairs = _fake_pairs("single.pdf", n_parents=5)
    with patch("paper_rag.indexing.indexer.parse_pdf", return_value=""), patch(
        "paper_rag.indexing.indexer.chunk_markdown_hierarchical", return_value=pairs
    ):
        indexer.index_file("single.pdf")

    assert indexer.list_papers() == ["single.pdf"]


# ---------------------------------------------------------------------------
# Indexer.index_directory
# ---------------------------------------------------------------------------


def test_index_directory_counts_per_file(indexer: Indexer, tmp_path: Path):
    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.4")
    (tmp_path / "b.pdf").write_bytes(b"%PDF-1.4")

    def fake_pairs_by_meta(text, meta, parent_size, child_size):
        n = 3 if "a.pdf" in meta.source_file else 5
        return _fake_pairs(meta.source_file, n_parents=n)

    with patch("paper_rag.indexing.indexer.parse_pdf", return_value=""), patch(
        "paper_rag.indexing.indexer.chunk_markdown_hierarchical",
        side_effect=fake_pairs_by_meta,
    ):
        results = indexer.index_directory(str(tmp_path))

    assert results.get("a.pdf") == 3
    assert results.get("b.pdf") == 5


def test_index_directory_ignores_non_pdf(indexer: Indexer, tmp_path: Path):
    (tmp_path / "note.txt").write_text("not a pdf")
    (tmp_path / "paper.pdf").write_bytes(b"%PDF-1.4")

    pairs = _fake_pairs("paper.pdf", n_parents=2)
    with patch("paper_rag.indexing.indexer.parse_pdf", return_value=""), patch(
        "paper_rag.indexing.indexer.chunk_markdown_hierarchical", return_value=pairs
    ):
        results = indexer.index_directory(str(tmp_path))

    assert "note.txt" not in results
    assert "paper.pdf" in results


# ---------------------------------------------------------------------------
# Integration — real PDF (skipped if not present)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("filename", ["DeepSeek-V3 Techincal Report.pdf"])
def test_index_real_pdf(filename: str, tmp_path: Path):
    path = os.path.join(PAPERS_DIR, filename)
    if not os.path.exists(path):
        pytest.skip(f"PDF not found: {path}")

    cfg = MagicMock()
    cfg.api_key = "fake-key"
    cfg.embed_model = "fake-model"
    cfg.chroma_path = str(tmp_path / "chroma")
    cfg.collection_name = "test_chunks"
    cfg.parent_chunk_size = 1000
    cfg.child_chunk_size = 200

    with (
        patch("paper_rag.indexing.indexer.get_config", return_value=cfg),
        patch("paper_rag.indexing.indexer.OpenAIEmbeddingFunction", return_value=FakeEF()),
        patch("paper_rag.indexing.indexer.OpenAI", return_value=_fake_openai()),
    ):
        real_indexer = Indexer()
        count = real_indexer.index_file(path)

    assert count > 0
    assert real_indexer.list_papers() == [path]
