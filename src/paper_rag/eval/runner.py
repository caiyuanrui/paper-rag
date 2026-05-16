"""Run RAGAS evaluation against the live RAG pipeline."""

import json
import statistics
import time
from pathlib import Path

from langchain_openai import ChatOpenAI
from ragas import evaluate
from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithoutReference,
    ResponseRelevancy,
)

from paper_rag.agents.graph import run_with_details
from paper_rag.config import get_config


def run(dataset_path: str) -> None:
    """Load a JSONL testset, run the RAG pipeline on each question, evaluate with RAGAS."""
    import os

    cfg = get_config()
    # RAGAS creates its own internal OpenAI clients via env var, not our Config object.
    os.environ.setdefault("OPENAI_API_KEY", cfg.api_key)
    records = [r for r in Path(dataset_path).read_text(encoding="utf-8").splitlines() if r.strip()]
    if not records:
        raise RuntimeError(f"Empty dataset: {dataset_path}")

    print(f"Running pipeline on {len(records)} questions…")
    samples: list[SingleTurnSample] = []
    latencies: list[float] = []

    for i, line in enumerate(records, 1):
        row = json.loads(line)
        question = row["user_input"]
        reference = row.get("reference", "")

        print(f"  [{i}/{len(records)}] {question[:60]}…")
        t0 = time.perf_counter()
        answer, chunks = run_with_details(question)
        latencies.append(time.perf_counter() - t0)
        contexts = [c.content for c in chunks]

        samples.append(
            SingleTurnSample(
                user_input=question,
                response=answer,
                retrieved_contexts=contexts,
                reference=reference or None,
            )
        )

    dataset = EvaluationDataset(samples=samples)  # type: ignore
    llm = LangchainLLMWrapper(ChatOpenAI(model=cfg.chat_model, api_key=cfg.api_key))  # type: ignore

    metrics = [
        Faithfulness(),  # answer grounded in context?
        ResponseRelevancy(),  # answer relevant to question?
        LLMContextPrecisionWithoutReference(),  # retrieved context relevant?
    ]

    print("\nEvaluating…")
    result = evaluate(dataset=dataset, metrics=metrics, llm=llm)

    df = result.to_pandas()  # type: ignore
    score_cols = [
        c
        for c in df.columns
        if c not in ("user_input", "response", "retrieved_contexts", "reference")
    ]

    print("\n=== RAGAS Evaluation Results ===")
    for col in score_cols:
        print(f"  {col:<40} {df[col].mean():.4f}")

    if latencies:
        sorted_lat = sorted(latencies)
        p50 = sorted_lat[len(sorted_lat) // 2]
        p95 = sorted_lat[min(int(len(sorted_lat) * 0.95), len(sorted_lat) - 1)]
        print("\n=== End-to-End Latency ===")
        print(f"  {'mean':<40} {statistics.mean(latencies):.2f}s")
        print(f"  {'p50':<40} {p50:.2f}s")
        print(f"  {'p95':<40} {p95:.2f}s")
        print(f"  {'min':<40} {min(latencies):.2f}s")
        print(f"  {'max':<40} {max(latencies):.2f}s")
