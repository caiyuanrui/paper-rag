"""Report corpus scale: paper count, chunk counts, BM25 index size."""

from __future__ import annotations


def report_scale() -> None:
    """Print a table of corpus-scale metrics."""
    from pathlib import Path

    from paper_rag.config import get_config
    from paper_rag.retriever.retriever import Retriever

    cfg = get_config()
    retriever = Retriever()

    n_child = retriever._collection.count()
    n_parent = retriever._parent_collection.count()
    n_summary = retriever._summary_collection.count()

    # Count unique indexed papers from parent collection metadata
    n_papers = 0
    if n_parent > 0:
        result = retriever._parent_collection.get(include=["metadatas"])
        source_files: set[str] = set()
        for meta in result["metadatas"] or []:
            if meta and meta.get("source_file"):
                source_files.add(str(meta["source_file"]))
        n_papers = len(source_files)

    bm25_path = Path(cfg.bm25_path)
    bm25_exists = bm25_path.exists()
    bm25_kb = bm25_path.stat().st_size / 1024 if bm25_exists else 0.0

    print("=== Corpus Scale ===")
    print(f"  {'Papers indexed':<38} {n_papers}")
    print(f"  {'Child chunks  (dense index)':<38} {n_child}")
    print(f"  {'Parent chunks (generation context)':<38} {n_parent}")
    print(f"  {'Paper summaries (coarse filter)':<38} {n_summary}")
    if n_papers:
        print(f"  {'Avg child chunks / paper':<38} {n_child / n_papers:.1f}")
        print(f"  {'Avg parent chunks / paper':<38} {n_parent / n_papers:.1f}")
    bm25_label = f"yes  ({bm25_kb:.1f} KB)" if bm25_exists else "no"
    print(f"  {'BM25 index':<38} {bm25_label}")
    print(f"  {'BM25 enabled in config':<38} {cfg.use_bm25}")
    print(f"  {'Top-k retrieval':<38} {cfg.top_k}")
    print(f"  {'Rerank top-n candidates':<38} {cfg.rerank_top_n}")
    print(f"  {'Papers pre-filtered per query':<38} {cfg.n_papers_filter}")
