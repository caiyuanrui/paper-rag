"""Gradio web UI for Paper RAG chat."""

from __future__ import annotations

import gradio as gr

from paper_rag.agents.graph import run
from paper_rag.indexing.indexer import Indexer


def _list_papers() -> str:
    try:
        papers = Indexer().list_papers()
    except Exception:
        return "_Failed to load paper list._"
    if not papers:
        return "_No papers indexed yet. Run `paper-rag index <path>` first._"
    return "\n".join(f"- {p}" for p in papers)


def _chat(message: str, history: list[dict], request: gr.Request) -> str:
    thread_id = request.session_hash
    return run(message, thread_id=thread_id)


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Paper RAG") as app:
        gr.Markdown("# Paper RAG")

        with gr.Row():
            with gr.Column(scale=3):
                gr.ChatInterface(
                    fn=_chat,
                    examples=[
                        "What are the main contributions of the papers?",
                        "Summarize the key findings.",
                        "Compare the scaling laws discussed.",
                    ],
                )

            with gr.Column(scale=1, min_width=200):
                gr.Markdown("### Indexed papers")
                paper_list = gr.Markdown(_list_papers())
                gr.Button("Refresh", size="sm").click(
                    fn=_list_papers, outputs=paper_list
                )

    return app


def launch(host: str = "127.0.0.1", port: int = 7860, share: bool = False) -> None:
    app = build_app()
    app.launch(server_name=host, server_port=port, share=share)
