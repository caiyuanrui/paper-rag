"""CLI entry point: index | list | chat"""

import argparse
import sys
from pathlib import Path


def cmd_index(args: argparse.Namespace) -> None:
    from paper_rag.indexing.indexer import Indexer

    indexer = Indexer()
    target = Path(args.path)

    if target.is_dir():
        print(f"Indexing directory: {target}")
        results = indexer.index_directory(str(target))
        total = sum(results.values())
        print(f"Done. {total} chunks across {len(results)} file(s).")
    elif target.suffix.lower() == ".pdf":
        print(f"Indexing file: {target}")
        n = indexer.index_file(str(target))
        print(f"Done. {n} chunks.")
    else:
        print(f"Error: {target} is not a PDF or directory.", file=sys.stderr)
        sys.exit(1)


def cmd_list(args: argparse.Namespace) -> None:
    from paper_rag.indexing.indexer import Indexer

    indexer = Indexer()
    papers = indexer.list_papers()
    if not papers:
        print("No papers indexed yet.")
    else:
        print(f"{len(papers)} paper(s) indexed:")
        for p in papers:
            print(f"  • {p}")


def cmd_eval_generate(args: argparse.Namespace) -> None:
    from paper_rag.eval.dataset import generate

    generate(output_path=args.output, size=args.size)


def cmd_eval_run(args: argparse.Namespace) -> None:
    from paper_rag.eval.runner import run

    run(dataset_path=args.dataset)


def cmd_eval_retrieval(args: argparse.Namespace) -> None:
    from paper_rag.eval.retrieval import evaluate_retrieval

    evaluate_retrieval(dataset_path=args.dataset, top_k=args.top_k)


def cmd_eval_scale(args: argparse.Namespace) -> None:
    from paper_rag.eval.scale import report_scale

    report_scale()


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run(
        "paper_rag.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


def cmd_ui(args: argparse.Namespace) -> None:
    from paper_rag.ui import launch

    launch(host=args.host, port=args.port, share=args.share)


def cmd_chat(args: argparse.Namespace) -> None:
    from paper_rag.agents.graph import run

    print("Paper RAG chat — type 'exit' or Ctrl-C to quit.\n")
    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not query or query.lower() in ("exit", "quit"):
            print("Bye.")
            break
        answer = run(query)
        print(f"\nAssistant: {answer}\n")


def main() -> None:
    parser = argparse.ArgumentParser(prog="paper-rag")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Index a PDF file or directory")
    p_index.add_argument("path", help="Path to a .pdf file or a directory of PDFs")
    p_index.set_defaults(func=cmd_index)

    p_list = sub.add_parser("list", help="List indexed papers")
    p_list.set_defaults(func=cmd_list)

    p_chat = sub.add_parser("chat", help="Start interactive chat")
    p_chat.set_defaults(func=cmd_chat)

    p_eval = sub.add_parser("eval", help="Evaluation tools")
    eval_sub = p_eval.add_subparsers(dest="eval_command", required=True)

    p_eval_gen = eval_sub.add_parser("generate", help="Generate a synthetic testset from indexed papers")
    p_eval_gen.add_argument("--output", default="eval_dataset.jsonl", help="Output JSONL path")
    p_eval_gen.add_argument("--size", type=int, default=20, help="Number of Q&A pairs to generate")
    p_eval_gen.set_defaults(func=cmd_eval_generate)

    p_eval_run = eval_sub.add_parser("run", help="Run RAGAS evaluation on a testset")
    p_eval_run.add_argument("--dataset", default="eval_dataset.jsonl", help="Path to JSONL testset")
    p_eval_run.set_defaults(func=cmd_eval_run)

    p_eval_ret = eval_sub.add_parser(
        "retrieval",
        help="Evaluate retrieval: context recall, rerank lift, per-stage latency",
    )
    p_eval_ret.add_argument("--dataset", default="eval_dataset.jsonl", help="Path to JSONL testset")
    p_eval_ret.add_argument("--top-k", type=int, default=5, help="Top-k chunks to retrieve")
    p_eval_ret.set_defaults(func=cmd_eval_retrieval)

    p_eval_scale = eval_sub.add_parser("scale", help="Report corpus scale metrics")
    p_eval_scale.set_defaults(func=cmd_eval_scale)

    p_serve = sub.add_parser("serve", help="Start the FastAPI server for the React UI")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true", help="Enable auto-reload (dev)")
    p_serve.set_defaults(func=cmd_serve)

    p_ui = sub.add_parser("ui", help="Launch Gradio web UI")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=7860)
    p_ui.add_argument("--share", action="store_true", help="Create a public Gradio link")
    p_ui.set_defaults(func=cmd_ui)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
