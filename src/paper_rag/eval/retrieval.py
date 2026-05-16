"""Retrieval-focused evaluation: context recall, rerank lift, per-stage latency."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import numpy as np


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-9 else 0.0


def _ndcg_at_k(chunk_contents: list[str], reference_emb: np.ndarray, k: int, cfg) -> float:
    """NDCG@k using cosine-similarity-to-reference as relevance score."""
    from openai import OpenAI

    contents = chunk_contents[:k]
    if not contents:
        return 0.0

    client = OpenAI(api_key=cfg.api_key)
    resp = client.embeddings.create(model=cfg.embed_model, input=contents)
    chunk_embs = np.array([d.embedding for d in resp.data])

    rels = np.array([_cosine_sim(e, reference_emb) for e in chunk_embs])
    dcg = float(sum(r / np.log2(i + 2) for i, r in enumerate(rels)))
    idcg = float(sum(r / np.log2(i + 2) for i, r in enumerate(np.sort(rels)[::-1])))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval(dataset_path: str, top_k: int = 5) -> None:
    """Retrieval evaluation with three signals:

    1. ContextRecall (RAGAS, LLM-based): how much of the reference answer is
       covered by the retrieved context.
    2. NDCG@k pre-rerank vs post-rerank (embedding-based): does the
       cross-encoder put the most reference-relevant chunks first?
    3. Per-stage latency breakdown (wall-clock, mean over all questions).

    Writes a summary table to stdout.
    """
    import os

    from langchain_openai import ChatOpenAI
    from openai import OpenAI
    from ragas import evaluate
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import ContextRecall

    from paper_rag.config import get_config
    from paper_rag.retriever.retriever import Retriever

    cfg = get_config()
    os.environ.setdefault("OPENAI_API_KEY", cfg.api_key)

    records = [r for r in Path(dataset_path).read_text(encoding="utf-8").splitlines() if r.strip()]
    if not records:
        raise RuntimeError(f"Empty dataset: {dataset_path}")

    print(f"Evaluating retrieval on {len(records)} questions  (top_k={top_k})…")

    retriever = Retriever()
    oai_client = OpenAI(api_key=cfg.api_key)

    ragas_samples: list[SingleTurnSample] = []
    pre_ndcgs: list[float] = []
    post_ndcgs: list[float] = []
    all_timings: dict[str, list[float]] = {}

    for i, line in enumerate(records, 1):
        row = json.loads(line)
        question: str = row["user_input"]
        reference: str = row.get("reference", "")

        print(f"  [{i}/{len(records)}] {question[:60]}…")

        pre_chunks, post_chunks, timings = retriever.retrieve_with_stages(question, top_k=top_k)

        for stage, t in timings.items():
            all_timings.setdefault(stage, []).append(t)

        # RAGAS sample (uses post-rerank chunks — the production result)
        ragas_samples.append(
            SingleTurnSample(
                user_input=question,
                response="",  # ContextRecall does not use response
                retrieved_contexts=[c.content for c in post_chunks],
                reference=reference or None,
            )
        )

        # NDCG comparison — only for questions with a reference answer
        if reference:
            ref_resp = oai_client.embeddings.create(model=cfg.embed_model, input=[reference])
            ref_emb = np.array(ref_resp.data[0].embedding)
            pre_ndcgs.append(_ndcg_at_k([c.content for c in pre_chunks], ref_emb, top_k, cfg))
            post_ndcgs.append(_ndcg_at_k([c.content for c in post_chunks], ref_emb, top_k, cfg))

    # --- RAGAS context recall ---
    print("\nRunning RAGAS ContextRecall (LLM judge)…")
    dataset = EvaluationDataset(samples=ragas_samples)  # type: ignore
    llm = LangchainLLMWrapper(ChatOpenAI(model=cfg.chat_model, api_key=cfg.api_key))  # type: ignore
    result = evaluate(dataset=dataset, metrics=[ContextRecall()], llm=llm)
    df = result.to_pandas()  # type: ignore
    recall = float(df["context_recall"].mean()) if "context_recall" in df.columns else float("nan")

    # --- Print results ---
    print("\n=== Retrieval Evaluation Results ===")
    print(f"  {'context_recall (RAGAS)':<42} {recall:.4f}")

    if pre_ndcgs and post_ndcgs:
        mean_pre = statistics.mean(pre_ndcgs)
        mean_post = statistics.mean(post_ndcgs)
        lift = mean_post - mean_pre
        print(f"  {'NDCG@k  pre-rerank  (embedding sim)':<42} {mean_pre:.4f}")
        print(f"  {'NDCG@k  post-rerank (embedding sim)':<42} {mean_post:.4f}")
        sign = "+" if lift >= 0 else ""
        print(f"  {'rerank lift  (Δ NDCG)':<42} {sign}{lift:.4f}")
    else:
        print("  (NDCG skipped — no reference answers in dataset)")

    print("\n=== Per-Stage Retrieval Latency (mean, seconds) ===")
    stage_order = ["summary_filter", "dense_search", "sparse_bm25", "rrf_fusion",
                   "child_fetch", "cross_encoder_rerank", "parent_fetch"]
    total = 0.0
    for stage in stage_order:
        if stage not in all_timings:
            continue
        mean_t = statistics.mean(all_timings[stage])
        total += mean_t
        print(f"  {stage:<42} {mean_t:.4f}s")
    print(f"  {'─' * 42}")
    print(f"  {'total retrieval':<42} {total:.4f}s")
