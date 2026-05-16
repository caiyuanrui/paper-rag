"""Index PDF papers into ChromaDB using hierarchical (parent-child) chunking."""

import pickle
from pathlib import Path
from typing import Union

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from openai import OpenAI
from rank_bm25 import BM25Okapi

from paper_rag.config import get_config
from paper_rag.indexing.parser import chunk_markdown_hierarchical, parse_pdf
from paper_rag.schemas import PaperChunk, PaperMeta


class Indexer:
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
        self._parent_chunk_size = cfg.parent_chunk_size
        self._child_chunk_size = cfg.child_chunk_size
        self._bm25_path = Path(cfg.bm25_path)
        self._openai = OpenAI(api_key=cfg.api_key)
        self._chat_model = cfg.chat_model

    def _parent_id(self, source_file: str, p_idx: int) -> str:
        return f"{Path(source_file).stem}_p{p_idx:04d}"

    def _child_id(self, source_file: str, p_idx: int, c_idx: int) -> str:
        return f"{Path(source_file).stem}_p{p_idx:04d}_c{c_idx:04d}"

    def _rebuild_bm25(self) -> None:
        """Rebuild BM25 index from all child chunks in ChromaDB and save to disk."""
        result = self._collection.get(include=["documents"])
        ids = result["ids"] or []
        docs = result["documents"] or []
        if not ids:
            return
        corpus = [doc.lower().split() for doc in docs]
        bm25 = BM25Okapi(corpus)
        self._bm25_path.parent.mkdir(parents=True, exist_ok=True)
        with self._bm25_path.open("wb") as f:
            pickle.dump({"ids": ids, "bm25": bm25}, f)

    def _generate_summary(
        self, pairs: list[tuple[PaperChunk, list[PaperChunk]]]
    ) -> str:
        """Generate a concise paper summary from the first few parent chunks."""
        sample = "\n\n".join(p.content for p, _ in pairs[:5])
        resp = self._openai.chat.completions.create(
            model=self._chat_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Write a concise 3-5 sentence summary of this academic paper "
                        "covering its main topic, methodology, and key contributions. "
                        "Be specific and factual."
                    ),
                },
                {"role": "user", "content": sample[:4000]},
            ],
            max_tokens=200,
        )
        return resp.choices[0].message.content.strip()  # type: ignore

    def index_file(self, pdf_path: str, bm25: bool = True) -> int:
        """Parse, chunk hierarchically, and store. Returns number of parent chunks."""
        meta = PaperMeta(source_file=pdf_path)
        text = parse_pdf(pdf_path)
        pairs = chunk_markdown_hierarchical(
            text, meta, self._parent_chunk_size, self._child_chunk_size
        )

        if not pairs:
            return 0

        parent_ids, parent_docs, parent_metas = [], [], []
        child_ids, child_docs, child_metas = [], [], []

        for p_idx, (parent, children) in enumerate(pairs):
            pid = self._parent_id(pdf_path, p_idx)
            parent_ids.append(pid)
            parent_docs.append(parent.content)
            parent_metas.append(_chunk_metadata(parent))

            for c_idx, child in enumerate(children):
                child_ids.append(self._child_id(pdf_path, p_idx, c_idx))
                child_docs.append(child.content)
                child_metas.append({**_chunk_metadata(child), "parent_id": pid})

        self._parent_collection.upsert(
            ids=parent_ids,
            documents=parent_docs,
            metadatas=parent_metas,
        )
        if child_ids:
            self._collection.upsert(
                ids=child_ids,
                documents=child_docs,
                metadatas=child_metas,
            )

        # Generate and store document-level summary for coarse paper filtering
        summary = self._generate_summary(pairs)
        self._summary_collection.upsert(
            ids=[Path(pdf_path).stem],
            documents=[summary],
            metadatas=[
                {
                    "source_file": pdf_path,
                    "title": meta.title or "",
                    "authors": ", ".join(meta.authors),
                }
            ],
        )

        if bm25:
            self._rebuild_bm25()
        return len(pairs)

    def index_directory(self, dir_path: str) -> dict[str, int]:
        results: dict[str, int] = {}
        for pdf in Path(dir_path).glob("*.pdf"):
            n = self.index_file(str(pdf), False)
            results[pdf.name] = n
            print(f"  {pdf.name}: {n} parent chunks")
        self._rebuild_bm25()
        return results

    def list_papers(self) -> list[str]:
        result = self._parent_collection.get(include=["metadatas"])
        seen: set[str] = set()
        for m in result["metadatas"] or []:
            src: str = m.get("source_file", "")  # type: ignore
            if src and src not in seen:
                seen.add(src)
        return sorted(seen)


def _chunk_metadata(chunk: PaperChunk) -> dict[str, Union[str, int]]:
    return {
        "source_file": chunk.paper.source_file,
        "title": chunk.paper.title,
        "authors": ", ".join(chunk.paper.authors),
        "chunk_type": chunk.chunk_type.value,
        "section_title": chunk.section_title,
        "page_number": chunk.page_number,
    }
