"""Tests for paper_rag.agents.rag_agent and paper_rag.agents.main_agent."""

import json
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

import paper_rag.agents.main_agent as main_module
from paper_rag.agents.main_agent import (
    _format_history,
    _format_retrieval_log,
    _messages_for_api,
)
from paper_rag.schemas import ChunkType, PaperChunk, PaperMeta

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_chunk(content: str = "chunk text", source_file: str = "paper.pdf") -> PaperChunk:
    return PaperChunk(
        content=content,
        chunk_type=ChunkType.SECTION,
        section_title="Methods",
        page_number=1,
        paper=PaperMeta(title="Test Paper", authors=["Alice"], source_file=source_file),
    )


def _completion(text: str) -> MagicMock:
    """Build a minimal mock chat completion response."""
    msg = MagicMock()
    msg.content = text
    choice = MagicMock()
    choice.message = msg
    resp = MagicMock()
    resp.choices = [choice]
    return resp


@pytest.fixture(autouse=True)
def reset_app():
    """Reset all module-level singletons before and after each test."""
    main_module._app = None
    main_module._app_streaming = None
    main_module._memory = None
    yield
    main_module._app = None
    main_module._app_streaming = None
    main_module._memory = None


@pytest.fixture
def fake_config():
    cfg = MagicMock()
    cfg.api_key = "fake-key"
    cfg.chat_model = "gpt-test"
    return cfg


@pytest.fixture
def graph(fake_config):
    """Compile a fresh main-agent graph with mocked OpenAI and RAGAgent."""
    mock_client = MagicMock()
    mock_rag = MagicMock()
    mock_rag.retrieve.return_value = ("rewritten q", [])

    with (
        patch("paper_rag.agents.main_agent.get_config", return_value=fake_config),
        patch("paper_rag.agents.main_agent.OpenAI", return_value=mock_client),
        patch("paper_rag.agents.main_agent.RAGAgent", return_value=mock_rag),
    ):
        from paper_rag.agents.main_agent import _build_graph

        app = _build_graph()
        yield app, mock_client, mock_rag


def _base_input(query: str = "test question") -> dict:
    """Minimal per-turn input for a fresh thread."""
    return {
        "query": query,
        "route": "direct",
        "current_chunks": [],
        "answer": "",
        "summary": "",
        "retrieval_log": [],
    }


# ---------------------------------------------------------------------------
# _format_history
# ---------------------------------------------------------------------------


def test_format_history_both_empty():
    assert _format_history("", []) == ""


def test_format_history_summary_only():
    result = _format_history("prior summary", [])
    assert "[Earlier conversation summary]" in result
    assert "prior summary" in result


def test_format_history_messages_only():
    msgs = [HumanMessage(content="hello"), AIMessage(content="hi")]
    result = _format_history("", msgs)
    assert "User: hello" in result
    assert "Assistant: hi" in result
    assert "[Earlier conversation summary]" not in result


def test_format_history_summary_and_messages():
    msgs = [HumanMessage(content="follow-up")]
    result = _format_history("old context", msgs)
    assert "[Earlier conversation summary]" in result
    assert "old context" in result
    assert "User: follow-up" in result


# ---------------------------------------------------------------------------
# _format_retrieval_log
# ---------------------------------------------------------------------------


def test_format_retrieval_log_empty():
    assert _format_retrieval_log([]) == "None"


def test_format_retrieval_log_single_entry():
    chunks = [_make_chunk(), _make_chunk()]
    log = [{"query": "attention mechanism", "chunks": chunks}]
    result = _format_retrieval_log(log)
    assert "attention mechanism" in result
    assert "2 chunk(s)" in result


def test_format_retrieval_log_multiple_entries():
    log = [
        {"query": "q1", "chunks": [_make_chunk()]},
        {"query": "q2", "chunks": []},
    ]
    result = _format_retrieval_log(log)
    assert "q1" in result
    assert "q2" in result


# ---------------------------------------------------------------------------
# _messages_for_api
# ---------------------------------------------------------------------------


def test_messages_for_api_first_role_is_system():
    result = _messages_for_api("sys prompt", "", [], "question")
    assert result[0]["role"] == "system"
    assert result[0]["content"] == "sys prompt"


def test_messages_for_api_last_role_is_user_with_query():
    result = _messages_for_api("sys", "", [], "my query")
    assert result[-1]["role"] == "user"
    assert result[-1]["content"] == "my query"


def test_messages_for_api_summary_adds_system_message():
    result = _messages_for_api("sys", "old summary", [], "q")
    system_msgs = [m for m in result if m["role"] == "system"]
    assert len(system_msgs) == 2
    assert "old summary" in system_msgs[1]["content"]


def test_messages_for_api_no_summary_single_system_message():
    result = _messages_for_api("sys", "", [], "q")
    system_msgs = [m for m in result if m["role"] == "system"]
    assert len(system_msgs) == 1


def test_messages_for_api_history_roles():
    msgs = [HumanMessage(content="q"), AIMessage(content="a")]
    result = _messages_for_api("sys", "", msgs, "new q")
    roles = [m["role"] for m in result]
    assert roles == ["system", "user", "assistant", "user"]


# ---------------------------------------------------------------------------
# RAGAgent
# ---------------------------------------------------------------------------


class TestRAGAgent:
    @pytest.fixture
    def rag(self, fake_config):
        mock_client = MagicMock()
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = []

        with (
            patch("paper_rag.agents.rag_agent.get_config", return_value=fake_config),
            patch("paper_rag.agents.rag_agent.OpenAI", return_value=mock_client),
            patch("paper_rag.agents.rag_agent.Retriever", return_value=mock_retriever),
        ):
            from paper_rag.agents.rag_agent import RAGAgent

            agent = RAGAgent()
            yield agent, mock_client, mock_retriever

    def test_retrieve_calls_rewrite_then_hyde_then_retriever(self, rag):
        agent, mock_client, mock_retriever = rag
        chunks = [_make_chunk()]
        mock_retriever.retrieve.return_value = chunks
        mock_client.chat.completions.create.side_effect = [
            _completion("rewritten query"),
            _completion("hypothetical passage"),
        ]

        rewritten, result_chunks = agent.retrieve("原始查询", history="some prior context")

        assert rewritten == "rewritten query"
        assert result_chunks is chunks
        mock_retriever.retrieve.assert_called_once_with(
            "hypothetical passage", sparse_query="rewritten query"
        )
        assert mock_client.chat.completions.create.call_count == 2

    def test_retrieve_without_history_omits_prefix(self, rag):
        agent, mock_client, mock_retriever = rag
        mock_client.chat.completions.create.side_effect = [
            _completion("q"),
            _completion("hyp"),
        ]
        agent.retrieve("my query", history="")

        first_call = mock_client.chat.completions.create.call_args_list[0]
        user_msgs = [
            m for m in first_call.kwargs["messages"] if m["role"] == "user"
        ]
        assert len(user_msgs) == 1
        assert "Conversation so far" not in user_msgs[0]["content"]

    def test_retrieve_with_history_includes_prefix(self, rag):
        agent, mock_client, mock_retriever = rag
        mock_client.chat.completions.create.side_effect = [
            _completion("q"),
            _completion("hyp"),
        ]
        agent.retrieve("my query", history="User: prior question\nAssistant: prior answer")

        first_call = mock_client.chat.completions.create.call_args_list[0]
        user_msgs = [
            m for m in first_call.kwargs["messages"] if m["role"] == "user"
        ]
        assert "Conversation so far" in user_msgs[0]["content"]

    def test_retrieve_returns_tuple(self, rag):
        agent, mock_client, _ = rag
        mock_client.chat.completions.create.side_effect = [
            _completion("rw"),
            _completion("hyp"),
        ]
        result = agent.retrieve("q")
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], str)
        assert isinstance(result[1], list)


# ---------------------------------------------------------------------------
# Main agent graph — routing
# ---------------------------------------------------------------------------


def test_direct_route_skips_rag(graph):
    app, mock_client, mock_rag = graph
    mock_client.chat.completions.create.side_effect = [
        _completion("direct"),
        _completion("42"),
    ]
    result = app.invoke(_base_input("what is 2+2?"), config={"configurable": {"thread_id": "t1"}})

    assert result["answer"] == "42"
    mock_rag.retrieve.assert_not_called()


def test_retrieve_route_calls_rag(graph):
    app, mock_client, mock_rag = graph
    chunks = [_make_chunk("relevant content")]
    mock_rag.retrieve.return_value = ("rewritten q", chunks)
    mock_client.chat.completions.create.side_effect = [
        _completion("retrieve"),
        _completion("paper says so"),
    ]
    result = app.invoke(_base_input("what does the paper say?"), config={"configurable": {"thread_id": "t2"}})

    assert result["answer"] == "paper says so"
    mock_rag.retrieve.assert_called_once()
    assert result["current_chunks"] == chunks


def test_reuse_route_skips_rag_and_reuses_chunks(graph):
    app, mock_client, mock_rag = graph
    chunks = [_make_chunk("cached chunk")]

    # First turn: retrieve
    mock_rag.retrieve.return_value = ("q", chunks)
    mock_client.chat.completions.create.side_effect = [
        _completion("retrieve"),
        _completion("first answer"),
    ]
    app.invoke(_base_input("first question"), config={"configurable": {"thread_id": "t3"}})
    mock_rag.retrieve.reset_mock()

    # Second turn: reuse
    mock_client.chat.completions.create.side_effect = [
        _completion("reuse"),
        _completion("second answer"),
    ]
    result = app.invoke(
        {"query": "follow-up", "route": "direct", "current_chunks": [], "answer": ""},
        config={"configurable": {"thread_id": "t3"}},
    )

    mock_rag.retrieve.assert_not_called()
    assert result["current_chunks"] == chunks
    assert result["answer"] == "second answer"


# ---------------------------------------------------------------------------
# Main agent graph — retrieval_log management
# ---------------------------------------------------------------------------


def test_retrieval_log_accumulates(graph):
    app, mock_client, mock_rag = graph
    mock_rag.retrieve.return_value = ("q", [_make_chunk()])

    for i in range(2):
        mock_client.chat.completions.create.side_effect = [
            _completion("retrieve"),
            _completion(f"answer{i}"),
        ]
        result = app.invoke(
            {"query": f"q{i}", "route": "direct", "current_chunks": [], "answer": ""},
            config={"configurable": {"thread_id": "t-log"}},
        )

    assert len(result["retrieval_log"]) == 2


def test_retrieval_log_capped_at_max(graph):
    app, mock_client, mock_rag = graph
    mock_rag.retrieve.return_value = ("q", [_make_chunk()])

    for i in range(main_module._MAX_RETRIEVAL_LOG + 2):
        mock_client.chat.completions.create.side_effect = [
            _completion("retrieve"),
            _completion("a"),
        ]
        result = app.invoke(
            {"query": f"q{i}", "route": "direct", "current_chunks": [], "answer": ""},
            config={"configurable": {"thread_id": "t-cap"}},
        )

    assert len(result["retrieval_log"]) == main_module._MAX_RETRIEVAL_LOG


# ---------------------------------------------------------------------------
# Main agent graph — memory (messages accumulate across turns)
# ---------------------------------------------------------------------------


def test_messages_accumulate_across_turns(graph):
    app, mock_client, mock_rag = graph
    config = {"configurable": {"thread_id": "t-mem"}}

    for i, q in enumerate(["first", "second"]):
        mock_client.chat.completions.create.side_effect = [
            _completion("direct"),
            _completion(f"answer{i}"),
        ]
        app.invoke(
            {"query": q, "route": "direct", "current_chunks": [], "answer": ""},
            config=config,
        )

    state = app.get_state(config)
    contents = [m.content for m in state.values["messages"]]
    assert "first" in contents
    assert "second" in contents


# ---------------------------------------------------------------------------
# Main agent graph — maybe_summarize
# ---------------------------------------------------------------------------


def test_maybe_summarize_no_op_below_threshold(graph):
    app, mock_client, mock_rag = graph
    mock_client.chat.completions.create.side_effect = [
        _completion("direct"),
        _completion("answer"),
    ]
    result = app.invoke(_base_input(), config={"configurable": {"thread_id": "t-nosumm"}})

    # Only 2 LLM calls (router + generate), no summarize call
    assert mock_client.chat.completions.create.call_count == 2
    assert result["summary"] == ""


def test_maybe_summarize_fires_above_threshold(graph):
    app, mock_client, mock_rag = graph
    config = {"configurable": {"thread_id": "t-summ"}}

    # Pre-populate state with messages above threshold
    n = main_module._SUMMARIZE_THRESHOLD + 2
    msgs = []
    for i in range(n // 2):
        msgs.append(HumanMessage(content=f"q{i}"))
        msgs.append(AIMessage(content=f"a{i}"))

    app.update_state(config, {**_base_input(), "messages": msgs})

    mock_client.chat.completions.create.side_effect = [
        _completion("this is the summary"),  # maybe_summarize
        _completion("direct"),               # router
        _completion("new answer"),           # generate
    ]
    result = app.invoke(
        {"query": "follow-up", "route": "direct", "current_chunks": [], "answer": ""},
        config=config,
    )

    assert mock_client.chat.completions.create.call_count == 3
    assert result["summary"] == "this is the summary"
    # Old messages removed — only KEEP_RECENT + new turn remain
    assert len(result["messages"]) <= main_module._KEEP_RECENT + 2


# ---------------------------------------------------------------------------
# Main agent graph — decompose route
# ---------------------------------------------------------------------------


def test_decompose_route_calls_rag_for_each_sub_query(graph):
    app, mock_client, mock_rag = graph
    sub_q1_chunks = [_make_chunk("chunk A")]
    sub_q2_chunks = [_make_chunk("chunk B")]
    mock_rag.retrieve.side_effect = [
        ("rewritten q1", sub_q1_chunks),
        ("rewritten q2", sub_q2_chunks),
    ]
    mock_client.chat.completions.create.side_effect = [
        _completion("decompose"),                                  # router
        _completion(json.dumps(["sub-q1", "sub-q2"])),            # decompose_rag_node
        _completion("synthesised answer"),                         # generate
    ]

    result = app.invoke(_base_input("complex multi-part question"), config={"configurable": {"thread_id": "t-dec"}})

    assert result["answer"] == "synthesised answer"
    assert mock_rag.retrieve.call_count == 2
    assert result["sub_queries"] == ["sub-q1", "sub-q2"]


def test_decompose_merges_and_deduplicates_chunks(graph):
    app, mock_client, mock_rag = graph
    shared = _make_chunk("shared content")  # same (source, section, page) → deduplicated
    unique = _make_chunk("unique content", source_file="other.pdf")
    mock_rag.retrieve.side_effect = [
        ("q1", [shared]),
        ("q2", [shared, unique]),
    ]
    mock_client.chat.completions.create.side_effect = [
        _completion("decompose"),
        _completion(json.dumps(["q1", "q2"])),
        _completion("answer"),
    ]

    result = app.invoke(_base_input("q"), config={"configurable": {"thread_id": "t-dedup"}})

    # shared appears twice in input but only once in merged output
    assert len(result["current_chunks"]) == 2


def test_decompose_fallback_on_invalid_json(graph):
    app, mock_client, mock_rag = graph
    mock_rag.retrieve.return_value = ("q", [_make_chunk()])
    mock_client.chat.completions.create.side_effect = [
        _completion("decompose"),
        _completion("not valid json at all"),  # decompose LLM returns garbage
        _completion("answer"),
    ]

    result = app.invoke(_base_input("question"), config={"configurable": {"thread_id": "t-fallback"}})

    # Falls back to single retrieve with original query
    assert mock_rag.retrieve.call_count == 1
    assert result["answer"] == "answer"


def test_decompose_updates_retrieval_log(graph):
    app, mock_client, mock_rag = graph
    mock_rag.retrieve.side_effect = [
        ("rw1", [_make_chunk()]),
        ("rw2", [_make_chunk()]),
    ]
    mock_client.chat.completions.create.side_effect = [
        _completion("decompose"),
        _completion(json.dumps(["q1", "q2"])),
        _completion("answer"),
    ]

    result = app.invoke(_base_input("question"), config={"configurable": {"thread_id": "t-dec-log"}})

    # Each sub-query gets its own log entry (capped at _MAX_RETRIEVAL_LOG)
    assert len(result["retrieval_log"]) == 2
    queries_in_log = [e["query"] for e in result["retrieval_log"]]
    assert "rw1" in queries_in_log
    assert "rw2" in queries_in_log
