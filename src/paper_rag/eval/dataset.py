"""Generate a RAGAS testset from indexed chunks and save to JSONL."""

import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.testset import TestsetGenerator

from paper_rag.config import get_config
from paper_rag.indexing.indexer import Indexer


def _load_chunks_as_docs(indexer: Indexer) -> list[Document]:
    """Pull all indexed chunks out of ChromaDB as LangChain Documents."""
    result = indexer._collection.get(include=["documents", "metadatas"])
    docs = []
    for text, meta in zip(result["documents"] or [], result["metadatas"] or []):
        docs.append(Document(page_content=text, metadata=meta or {}))
    return docs


def generate(output_path: str, size: int = 20) -> None:
    import os
    """Generate a synthetic testset and save to JSONL.

    Each line: {"user_input": "...", "reference": "..."}
    The file is meant to be fixed — regenerate only when the paper corpus changes.
    """
    cfg = get_config()
    os.environ.setdefault("OPENAI_API_KEY", cfg.api_key)

    llm = LangchainLLMWrapper(ChatOpenAI(model=cfg.chat_model, api_key=cfg.api_key))
    embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model=cfg.embed_model, api_key=cfg.api_key)
    )

    indexer = Indexer()
    docs = _load_chunks_as_docs(indexer)
    if not docs:
        raise RuntimeError("No indexed chunks found. Run `paper-rag index` first.")

    print(f"Generating testset from {len(docs)} chunks (target size={size})…")
    generator = TestsetGenerator(llm=llm, embedding_model=embeddings)
    testset = generator.generate_with_langchain_docs(docs, testset_size=size)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = testset.to_pandas()

    with out.open("w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            record = {
                "user_input": row.get("user_input", ""),
                "reference": row.get("reference", ""),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Saved {len(df)} samples → {out}")
