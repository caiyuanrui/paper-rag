"""Main agent: context management (summarize) → route → RAG sub-agent / direct."""

import asyncio
import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Annotated, AsyncGenerator, Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph, add_messages
from openai import OpenAI
from typing_extensions import TypedDict

from paper_rag.agents.rag_agent import RAGAgent
from paper_rag.config import get_config
from paper_rag.schemas import PaperChunk

_SUMMARIZE_THRESHOLD = 20  # summarize when message count exceeds this
_KEEP_RECENT = 6           # messages to retain after summarisation
_MAX_RETRIEVAL_LOG = 3     # cap on stored retrieval entries


class MainAgentState(TypedDict):
    query: str
    messages: Annotated[list[AnyMessage], add_messages]
    summary: str                      # LLM-generated summary of compressed history
    retrieval_log: list[dict]         # [{"query": str, "chunks": list[PaperChunk]}]
    current_chunks: list[PaperChunk]  # chunks used in this turn
    sub_queries: list[str]            # decomposed sub-questions (decompose path only)
    answer: str
    route: Literal["retrieve", "decompose", "reuse", "direct"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_history(summary: str, messages: list[AnyMessage]) -> str:
    parts: list[str] = []
    if summary:
        parts.append(f"[Earlier conversation summary]\n{summary}")
    for m in messages:
        role = "User" if m.type == "human" else "Assistant"
        parts.append(f"{role}: {m.content}")
    return "\n".join(parts)


def _format_retrieval_log(log: list[dict]) -> str:
    if not log:
        return "None"
    return "\n".join(
        f'{i}. Query: "{e["query"]}" → {len(e["chunks"])} chunk(s)'
        for i, e in enumerate(log, 1)
    )


def _messages_for_api(
    system: str,
    summary: str,
    messages: list[AnyMessage],
    query: str,
) -> list[dict]:
    result: list[dict] = [{"role": "system", "content": system}]
    if summary:
        result.append({"role": "system", "content": f"Earlier conversation summary:\n{summary}"})
    for m in messages:
        role = "user" if m.type == "human" else "assistant"
        result.append({"role": role, "content": m.content})
    result.append({"role": "user", "content": query})
    return result


def _build_generate_messages(
    chunks: list[PaperChunk],
    summary: str,
    messages: list[AnyMessage],
    query: str,
) -> list[dict]:
    """Build the OpenAI messages list for the generate step (shared by node and streaming)."""
    if chunks:
        context = "\n\n---\n\n".join(
            f"[{c.paper.source_file} | {c.section_title} | p.{c.page_number}]\n{c.content}"
            for c in chunks
        )
        system_prompt = (
            "You are a research assistant. Answer the question using only the provided context. "
            "The context header format is [source file | section title | page number (1-indexed)]. "
            "Cite sources as (filename, page N). "
            "If no relevant context is found, ask the user to clarify.\n\n"
            f"Context:\n{context}"
        )
    else:
        system_prompt = "You are a helpful research assistant."
    return _messages_for_api(system_prompt, summary, messages, query)


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

# Shared MemorySaver — both the normal and streaming-interrupt graphs write here
_memory: MemorySaver | None = None


def _get_memory() -> MemorySaver:
    global _memory
    if _memory is None:
        _memory = MemorySaver()
    return _memory


def _build_graph(interrupt_before: list[str] | None = None):
    cfg = get_config()
    client = OpenAI(api_key=cfg.api_key)
    rag_agent = RAGAgent()

    # --- maybe_summarize ---

    def maybe_summarize(state: MainAgentState) -> dict:
        messages = state["messages"]
        if len(messages) <= _SUMMARIZE_THRESHOLD:
            return {}

        old_msgs = messages[:-_KEEP_RECENT]
        existing = state.get("summary", "")
        history_str = _format_history(existing, old_msgs)

        resp = client.chat.completions.create(
            model=cfg.chat_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Summarize the following conversation history concisely. "
                        "Preserve key facts, questions asked, and answers given. "
                        "Write in third person. Be brief."
                    ),
                },
                {"role": "user", "content": history_str},
            ],
            max_tokens=300,
        )
        new_summary = resp.choices[0].message.content.strip()  # type: ignore

        return {
            "summary": new_summary,
            "messages": [RemoveMessage(id=m.id) for m in old_msgs],
        }

    # --- router ---

    def router(state: MainAgentState) -> dict:
        history_str = _format_history(state.get("summary", ""), state["messages"])
        log_str = _format_retrieval_log(state.get("retrieval_log", []))

        resp = client.chat.completions.create(
            model=cfg.chat_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a routing assistant for an academic paper Q&A system.\n"
                        "Given the conversation history, past retrievals, and the latest question, "
                        "choose exactly one of:\n"
                        "- 'retrieve': a single new search in the paper database is needed\n"
                        "- 'decompose': the question has multiple distinct aspects that each need a separate search\n"
                        "- 'reuse': the most recent retrieval already contains relevant information\n"
                        "- 'direct': can be answered from general knowledge or conversation context\n"
                        "Reply with exactly one word."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Conversation:\n{history_str}\n\n"
                        f"Past retrievals:\n{log_str}\n\n"
                        f"Question: {state['query']}"
                    ),
                },
            ],
            max_tokens=5,
        )
        decision = resp.choices[0].message.content.strip().lower()  # type: ignore
        if "decompose" in decision:
            route: Literal["retrieve", "decompose", "reuse", "direct"] = "decompose"
        elif "retrieve" in decision:
            route = "retrieve"
        elif "reuse" in decision:
            route = "reuse"
        else:
            route = "direct"

        result: dict = {"route": route}
        if route == "reuse" and state.get("retrieval_log"):
            result["current_chunks"] = state["retrieval_log"][-1]["chunks"]
        elif route == "direct":
            result["current_chunks"] = []
        return result

    # --- rag_node ---

    def rag_node(state: MainAgentState) -> dict:
        history_str = _format_history(state.get("summary", ""), state["messages"])
        rewritten, chunks = rag_agent.retrieve(state["query"], history_str)

        log = list(state.get("retrieval_log", []))
        log.append({"query": rewritten, "chunks": chunks})
        log = log[-_MAX_RETRIEVAL_LOG:]

        return {
            "current_chunks": chunks,
            "retrieval_log": log,
        }

    # --- decompose_rag_node ---

    def decompose_rag_node(state: MainAgentState) -> dict:
        history_str = _format_history(state.get("summary", ""), state["messages"])

        resp = client.chat.completions.create(
            model=cfg.chat_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a query decomposition assistant for an academic paper search engine. "
                        "Split the user's question into 2–4 independent sub-questions, each suitable "
                        "for a separate database search. Translate to English if needed. "
                        'Output ONLY a JSON array of strings: ["sub-question 1", "sub-question 2", ...]'
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Conversation so far:\n{history_str}\n\nQuestion: {state['query']}"
                        if history_str
                        else state["query"]
                    ),
                },
            ],
            max_tokens=200,
        )
        raw = resp.choices[0].message.content.strip()  # type: ignore
        try:
            sub_queries: list[str] = json.loads(raw)
            if not isinstance(sub_queries, list) or not sub_queries:
                raise ValueError("empty or non-list")
        except (json.JSONDecodeError, ValueError):
            sub_queries = [state["query"]]

        def _retrieve(q: str) -> tuple[str, list[PaperChunk]]:
            return rag_agent.retrieve(q, history_str)

        results: list[tuple[str, list[PaperChunk]]] = []
        with ThreadPoolExecutor(max_workers=len(sub_queries)) as executor:
            futures = {executor.submit(_retrieve, q): q for q in sub_queries}
            for future in as_completed(futures):
                try:
                    results.append(future.result())
                except Exception:
                    pass

        seen: set[tuple] = set()
        merged_chunks: list[PaperChunk] = []
        for _, chunks in results:
            for c in chunks:
                key = (c.paper.source_file, c.section_title, c.page_number)
                if key not in seen:
                    seen.add(key)
                    merged_chunks.append(c)

        log = list(state.get("retrieval_log", []))
        for rewritten, chunks in results:
            log.append({"query": rewritten, "chunks": chunks})
        log = log[-_MAX_RETRIEVAL_LOG:]

        return {
            "sub_queries": sub_queries,
            "current_chunks": merged_chunks,
            "retrieval_log": log,
        }

    # --- generate ---

    def generate(state: MainAgentState) -> dict:
        api_msgs = _build_generate_messages(
            state.get("current_chunks", []),
            state.get("summary", ""),
            state["messages"],
            state["query"],
        )
        resp = client.chat.completions.create(model=cfg.chat_model, messages=api_msgs)
        answer = resp.choices[0].message.content.strip()  # type: ignore

        return {
            "answer": answer,
            "messages": [
                HumanMessage(content=state["query"]),
                AIMessage(content=answer),
            ],
        }

    # --- routing edge ---

    def route_edge(state: MainAgentState) -> Literal["rag_node", "decompose_rag_node", "generate"]:
        if state["route"] == "retrieve":
            return "rag_node"
        if state["route"] == "decompose":
            return "decompose_rag_node"
        return "generate"

    # --- assemble ---

    graph = StateGraph(MainAgentState)
    graph.add_node("maybe_summarize", maybe_summarize)
    graph.add_node("router", router)
    graph.add_node("rag_node", rag_node)
    graph.add_node("decompose_rag_node", decompose_rag_node)
    graph.add_node("generate", generate)

    graph.add_edge(START, "maybe_summarize")
    graph.add_edge("maybe_summarize", "router")
    graph.add_conditional_edges("router", route_edge)
    graph.add_edge("rag_node", "generate")
    graph.add_edge("decompose_rag_node", "generate")
    graph.add_edge("generate", END)

    return graph.compile(
        checkpointer=_get_memory(),
        interrupt_before=interrupt_before or [],
    )


_app = None
_app_streaming = None


def _get_app():
    global _app
    if _app is None:
        _app = _build_graph()
    return _app


def _get_app_streaming():
    global _app_streaming
    if _app_streaming is None:
        _app_streaming = _build_graph(interrupt_before=["generate"])
    return _app_streaming


def _turn_input(query: str) -> dict:
    """Fields reset each turn; persistent fields (summary, retrieval_log, messages)
    are preserved by MemorySaver and must NOT be included here."""
    return {
        "query": query,
        "route": "direct",
        "current_chunks": [],
        "sub_queries": [],
        "answer": "",
    }


def _fresh_input(query: str) -> dict:
    """Full initial state for the first call on a new thread."""
    return {**_turn_input(query), "summary": "", "retrieval_log": [], "sub_queries": []}


def run(query: str, thread_id: str = "default") -> str:
    app = _get_app()
    config = {"configurable": {"thread_id": thread_id}}
    state = app.get_state(config)
    input_state = _fresh_input(query) if not state.values else _turn_input(query)
    result = app.invoke(input_state, config=config)
    return result["answer"]


def run_with_details(query: str) -> tuple[str, list[PaperChunk]]:
    """Run in an isolated thread (for evaluation). Returns (answer, chunks)."""
    app = _get_app()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = app.invoke(_fresh_input(query), config=config)
    return result["answer"], result.get("current_chunks", [])


async def run_streaming(query: str, thread_id: str = "default") -> AsyncGenerator[str, None]:
    """Stream the answer token-by-token. Routing and retrieval run synchronously first."""
    cfg = get_config()
    app = _get_app_streaming()
    config = {"configurable": {"thread_id": thread_id}}

    state = app.get_state(config)
    input_state = _fresh_input(query) if not state.values else _turn_input(query)

    # Run non-streaming phase: maybe_summarize → router → [rag / decompose]
    # interrupt_before=["generate"] ensures this stops before generation
    await asyncio.to_thread(app.invoke, input_state, config)

    # Read prepared state
    sv = app.get_state(config).values
    api_msgs = _build_generate_messages(
        sv.get("current_chunks", []),
        sv.get("summary", ""),
        sv.get("messages", []),
        query,
    )

    # Stream tokens from OpenAI in a background thread, forwarding to an async queue
    client = OpenAI(api_key=cfg.api_key)
    loop = asyncio.get_running_loop()
    token_queue: asyncio.Queue[str | None] = asyncio.Queue()

    def _stream() -> None:
        try:
            stream = client.chat.completions.create(
                model=cfg.chat_model, messages=api_msgs, stream=True
            )
            for chunk in stream:
                token = chunk.choices[0].delta.content or ""
                if token:
                    loop.call_soon_threadsafe(token_queue.put_nowait, token)
        finally:
            loop.call_soon_threadsafe(token_queue.put_nowait, None)  # sentinel

    threading.Thread(target=_stream, daemon=True).start()

    full_answer = ""
    while True:
        token = await token_queue.get()
        if token is None:
            break
        full_answer += token
        yield token

    # Persist state as if generate ran (moves graph pointer past generate → END)
    app.update_state(
        config,
        {
            "answer": full_answer,
            "messages": [HumanMessage(content=query), AIMessage(content=full_answer)],
        },
        as_node="generate",
    )
