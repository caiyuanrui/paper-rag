"""Hybrid retrieval: dense (ChromaDB) + sparse (BM25) fused with RRF."""

import pickle
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from paper_rag.config import get_config
from paper_rag.schemas import ChunkType, PaperChunk, PaperMeta


def _rrf_score(rank: int, k: int) -> float:
    return 1.0 / (k + rank)


def _reciprocal_rank_fusion(
    dense_ids: list[str],
    sparse_ids: list[str],
    k: int = 60,
) -> list[str]:
    """Merge two ranked lists via RRF. Returns IDs sorted by descending fused score."""
    scores: dict[str, float] = {}
    for rank, cid in enumerate(dense_ids):
        scores[cid] = scores.get(cid, 0.0) + _rrf_score(rank, k)
    for rank, cid in enumerate(sparse_ids):
        scores[cid] = scores.get(cid, 0.0) + _rrf_score(rank, k)
    return sorted(scores, key=lambda x: scores[x], reverse=True)


class Retriever:
    def __init__(self) -> None:
        cfg = get_config()
        self._client = chromadb.PersistentClient(cfg.chroma_path)
        self._ef = OpenAIEmbeddingFunction(
            api_key=cfg.api_key,
            model_name=cfg.embed_model,
        )
        self._collection = self._client.get_or_create_collection(
            cfg.collection_name,
            embedding_function=self._ef,  # type: ignore
        )
        self._parent_collection = self._client.get_or_create_collection(
            f"{cfg.collection_name}_parents",
            embedding_function=self._ef,  # type: ignore
        )
        self._summary_collection = self._client.get_or_create_collection(
            f"{cfg.collection_name}_summaries",
            embedding_function=self._ef,  # type: ignore
        )
        self._n_papers_filter = cfg.n_papers_filter
        self._top_k = cfg.top_k
        self._rrf_k = cfg.rrf_k
        self._rerank_top_n = cfg.rerank_top_n
        self._use_bm25 = cfg.use_bm25
        self._bm25_path = Path(cfg.bm25_path)
        self._bm25: BM25Okapi | None = None
        self._bm25_ids: list[str] = []
        self._load_bm25()
        self._reranker = CrossEncoder(cfg.rerank_model)

    def _load_bm25(self) -> None:
        if self._bm25_path.exists():
            with self._bm25_path.open("rb") as f:
                data = pickle.load(f)
            self._bm25 = data["bm25"]
            self._bm25_ids = data["ids"]

    def _summary_filter(self, query: str) -> dict | None:
        """Return a ChromaDB where-clause restricting search to the top-N relevant papers.

        Queries the document-level summary collection semantically.
        Returns None when the summary collection is empty (no summaries indexed yet).
        """
        n_summaries = self._summary_collection.count()
        if n_summaries == 0:
            return None
        n = min(self._n_papers_filter, n_summaries)
        result = self._summary_collection.query(
            query_texts=[query],
            n_results=n,
            include=["metadatas"],
        )
        source_files = [
            m["source_file"]
            for m in (result["metadatas"][0] if result["metadatas"] else [])
            if m and m.get("source_file")
        ]
        if not source_files:
            return None
        # If all papers are selected anyway, skip the filter
        if len(source_files) >= n_summaries:
            return None
        return {"source_file": {"$in": source_files}}

    def _sparse_search(self, query: str, k: int) -> list[str]:
        """Return top-k child chunk IDs by BM25 score."""
        if self._bm25 is None or not self._bm25_ids:
            return []
        tokens = query.lower().split()
        scores = self._bm25.get_scores(tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self._bm25_ids[i] for i in top_indices]

    def retrieve(
        self,
        query: str,
        sparse_query: str | None = None,
        paper_filter: str | None = None,
        top_k: int | None = None,
    ) -> list[PaperChunk]:
        k = top_k or self._top_k
        # Fetch more candidates than needed so the reranker has room to work
        candidate_n = max(k, self._rerank_top_n)

        # 0. Coarse paper filter via document summaries
        # Uses the dense query (HyDE hypothesis) for semantic matching against summaries
        if paper_filter:
            where = {"source_file": paper_filter}
        else:
            where = self._summary_filter(query)

        # 1. Dense search — get child chunk IDs
        dense_result = self._collection.query(
            query_texts=[query],
            n_results=candidate_n,
            where=where,  # type: ignore
            include=["metadatas"],
        )
        dense_ids: list[str] = dense_result.get("ids", [[]])[0]
        dense_metas: dict[str, dict] = {
            cid: (m or {})
            for cid, m in zip(dense_ids, dense_result["metadatas"][0] if dense_result["metadatas"] else [])
        }

        # 2. Sparse search — BM25 with original user query (not HyDE hypothesis)
        sparse_ids = self._sparse_search(sparse_query or query, candidate_n) if self._use_bm25 else []

        # 3. RRF — fuse and re-rank (or just use dense order if BM25 disabled)
        fused_child_ids = (
            _reciprocal_rank_fusion(dense_ids, sparse_ids, self._rrf_k)[:candidate_n]
            if sparse_ids
            else dense_ids[:candidate_n]
        )

        # 4. Ensure all fused child IDs have metadatas (BM25-only hits may be missing)
        missing = [cid for cid in fused_child_ids if cid not in dense_metas]
        if missing:
            extra = self._collection.get(ids=missing, include=["metadatas"])
            for cid, m in zip(extra["ids"] or [], extra["metadatas"] or []):
                dense_metas[cid] = m or {}

        # 5. Fetch child documents for reranking (200 tokens, fits cross-encoder limit)
        child_doc_result = self._collection.get(ids=fused_child_ids, include=["documents"])
        child_docs: dict[str, str] = {
            cid: doc
            for cid, doc in zip(child_doc_result["ids"] or [], child_doc_result["documents"] or [])
        }

        # 6. Rerank on child chunks — cross-encoder scores (query, child) pairs accurately
        rerank_query = sparse_query or query
        scores = self._reranker.predict(
            [(rerank_query, child_docs.get(cid, "")) for cid in fused_child_ids]
        )
        ranked_child_ids = [
            cid for _, cid in sorted(zip(scores, fused_child_ids), key=lambda x: x[0], reverse=True)
        ]

        # 7. Resolve top-k unique parent IDs in rerank order
        seen_parents: set[str] = set()
        parent_ids: list[str] = []
        for cid in ranked_child_ids:
            pid = dense_metas.get(cid, {}).get("parent_id", "")
            if pid and pid not in seen_parents:
                seen_parents.add(pid)
                parent_ids.append(pid)
            if len(parent_ids) >= k:
                break

        if not parent_ids:
            return []

        # 8. Fetch parent chunks for generation context (in rerank order)
        parent_result = self._parent_collection.get(
            ids=parent_ids,
            include=["documents", "metadatas"],
        )
        # ChromaDB get() doesn't preserve input order — reorder by parent_ids
        id_to_result = {
            pid: (doc, meta)
            for pid, doc, meta in zip(
                parent_result["ids"] or [],
                parent_result["documents"] or [],
                parent_result["metadatas"] or [],
            )
        }
        chunks: list[PaperChunk] = []
        for pid in parent_ids:
            if pid not in id_to_result:
                continue
            doc, meta = id_to_result[pid]
            meta = meta or {}
            paper = PaperMeta(
                title=meta.get("title", ""),  # type: ignore
                authors=[a for a in (meta.get("authors", "") or "").split(", ") if a],  # type: ignore
                source_file=meta.get("source_file", ""),  # type: ignore
            )
            chunks.append(
                PaperChunk(
                    content=doc,
                    chunk_type=ChunkType(meta.get("chunk_type", "other")),
                    section_title=meta.get("section_title", ""),  # type: ignore
                    page_number=int(meta.get("page_number", 0)),  # type: ignore
                    paper=paper,
                )
            )
        return chunks

    def retrieve_with_stages(
        self,
        query: str,
        sparse_query: str | None = None,
        paper_filter: str | None = None,
        top_k: int | None = None,
    ) -> tuple[list[PaperChunk], list[PaperChunk], dict[str, float]]:
        """Like retrieve() but also returns pre-rerank chunks and per-stage wall-clock timings.

        Returns:
            pre_rerank_chunks: top-k parents resolved from RRF order (before cross-encoder)
            post_rerank_chunks: top-k parents resolved after cross-encoder reranking
            timings: stage name → seconds (reflects production retrieve() latency)
        """
        import time

        k = top_k or self._top_k
        candidate_n = max(k, self._rerank_top_n)
        timings: dict[str, float] = {}

        # 0. Summary filter
        t0 = time.perf_counter()
        if paper_filter:
            where: dict | None = {"source_file": paper_filter}
        else:
            where = self._summary_filter(query)
        timings["summary_filter"] = time.perf_counter() - t0

        # 1. Dense search
        t0 = time.perf_counter()
        dense_result = self._collection.query(
            query_texts=[query],
            n_results=candidate_n,
            where=where,  # type: ignore
            include=["metadatas"],
        )
        dense_ids: list[str] = dense_result.get("ids", [[]])[0]
        dense_metas: dict[str, dict] = {
            cid: (m or {})
            for cid, m in zip(dense_ids, dense_result["metadatas"][0] if dense_result["metadatas"] else [])
        }
        timings["dense_search"] = time.perf_counter() - t0

        # 2. Sparse search
        t0 = time.perf_counter()
        sparse_ids = self._sparse_search(sparse_query or query, candidate_n) if self._use_bm25 else []
        timings["sparse_bm25"] = time.perf_counter() - t0

        # 3. RRF fusion
        t0 = time.perf_counter()
        fused_child_ids = (
            _reciprocal_rank_fusion(dense_ids, sparse_ids, self._rrf_k)[:candidate_n]
            if sparse_ids
            else dense_ids[:candidate_n]
        )
        timings["rrf_fusion"] = time.perf_counter() - t0

        # 4. Fetch missing metas (BM25-only hits)
        missing = [cid for cid in fused_child_ids if cid not in dense_metas]
        if missing:
            extra = self._collection.get(ids=missing, include=["metadatas"])
            for cid, m in zip(extra["ids"] or [], extra["metadatas"] or []):
                dense_metas[cid] = m or {}

        # 5. Child doc fetch
        t0 = time.perf_counter()
        child_doc_result = self._collection.get(ids=fused_child_ids, include=["documents"])
        child_docs: dict[str, str] = {
            cid: doc
            for cid, doc in zip(child_doc_result["ids"] or [], child_doc_result["documents"] or [])
        }
        timings["child_fetch"] = time.perf_counter() - t0

        # 6. Cross-encoder rerank
        t0 = time.perf_counter()
        rerank_query = sparse_query or query
        scores = self._reranker.predict(
            [(rerank_query, child_docs.get(cid, "")) for cid in fused_child_ids]
        )
        ranked_child_ids = [
            cid for _, cid in sorted(zip(scores, fused_child_ids), key=lambda x: x[0], reverse=True)
        ]
        timings["cross_encoder_rerank"] = time.perf_counter() - t0

        # Helper: resolve top-k unique parent chunks from an ordered child ID list
        def _resolve_parents(child_ids: list[str]) -> list[PaperChunk]:
            seen_parents: set[str] = set()
            pids: list[str] = []
            for cid in child_ids:
                pid = dense_metas.get(cid, {}).get("parent_id", "")
                if pid and pid not in seen_parents:
                    seen_parents.add(pid)
                    pids.append(pid)
                if len(pids) >= k:
                    break
            if not pids:
                return []
            pr = self._parent_collection.get(ids=pids, include=["documents", "metadatas"])
            id_to_result = {
                pid: (doc, meta)
                for pid, doc, meta in zip(
                    pr["ids"] or [], pr["documents"] or [], pr["metadatas"] or []
                )
            }
            result_chunks: list[PaperChunk] = []
            for pid in pids:
                if pid not in id_to_result:
                    continue
                doc, meta = id_to_result[pid]
                meta = meta or {}
                paper = PaperMeta(
                    title=meta.get("title", ""),  # type: ignore
                    authors=[a for a in (meta.get("authors", "") or "").split(", ") if a],  # type: ignore
                    source_file=meta.get("source_file", ""),  # type: ignore
                )
                result_chunks.append(PaperChunk(
                    content=doc,
                    chunk_type=ChunkType(meta.get("chunk_type", "other")),
                    section_title=meta.get("section_title", ""),  # type: ignore
                    page_number=int(meta.get("page_number", 0)),  # type: ignore
                    paper=paper,
                ))
            return result_chunks

        # 7. Pre-rerank: resolve parents in RRF order (before cross-encoder)
        pre_rerank_chunks = _resolve_parents(fused_child_ids)

        # 8. Post-rerank: resolve parents in cross-encoder order (production path)
        t0 = time.perf_counter()
        post_rerank_chunks = _resolve_parents(ranked_child_ids)
        timings["parent_fetch"] = time.perf_counter() - t0

        return pre_rerank_chunks, post_rerank_chunks, timings
