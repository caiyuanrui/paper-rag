"""Stateless RAG sub-agent: query rewriting → HyDE → retrieval."""

from openai import OpenAI

from paper_rag.config import get_config
from paper_rag.retriever.retriever import Retriever
from paper_rag.schemas import PaperChunk


class RAGAgent:
    """Stateless retrieval sub-agent.

    Accepts a query and a history string (formatted by the caller),
    performs rewrite → HyDE → retrieval, and returns the rewritten
    query alongside the retrieved chunks. Generation is left to the
    main agent so it can incorporate the full managed context.
    """

    def __init__(self) -> None:
        cfg = get_config()
        self._client = OpenAI(api_key=cfg.api_key)
        self._model = cfg.chat_model
        self._retriever = Retriever()

    def _rewrite_query(self, query: str, history: str) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a query rewriting assistant for an academic paper search engine. "
                        "Rewrite the user's question into a concise, self-contained English query. "
                        "Rules:\n"
                        "1. Translate to English if the input is in another language.\n"
                        "2. Resolve pronouns and references (e.g. 'it', 'this method', '它') "
                        "using the conversation history.\n"
                        "3. Fix spelling and grammar errors.\n"
                        "4. Keep it short — one sentence. Output only the rewritten query, nothing else."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Conversation so far:\n{history}\n\nQuestion: {query}" if history else query,
                },
            ],
            max_tokens=80,
        )
        return resp.choices[0].message.content.strip()  # type: ignore

    def _hyde(self, query: str, history: str) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert research assistant. Given the user's question, "
                        "write a short hypothetical passage (2-4 sentences) as if excerpted "
                        "directly from an academic paper that answers the question. "
                        "Use formal academic English. Do not explain or introduce — just write the passage."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Conversation so far:\n{history}\n\nQuestion: {query}" if history else query,
                },
            ],
            max_tokens=200,
        )
        return resp.choices[0].message.content.strip()  # type: ignore

    def retrieve(self, query: str, history: str = "") -> tuple[str, list[PaperChunk]]:
        """Rewrite → HyDE → retrieve. Returns (rewritten_query, chunks)."""
        rewritten = self._rewrite_query(query, history)
        hypothesis = self._hyde(rewritten, history)
        chunks = self._retriever.retrieve(hypothesis, sparse_query=rewritten)
        return rewritten, chunks
