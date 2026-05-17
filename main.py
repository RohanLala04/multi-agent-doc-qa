"""
CLI interface for the Multi-Agent Document Q&A system.

Usage:
    # Ingest documents and enter interactive Q&A
    python main.py --docs data/sample1.txt data/sample2.txt

    # Use a saved vector store
    python main.py --load-store vectorstore/

    # Single query mode
    python main.py --docs data/ --query "What is the main argument?"
"""

import argparse
import glob
import os
import sys
import json
from datetime import datetime

from agents import MultiAgentCoordinator, AgentConfig


def find_documents(paths: list[str]) -> list[str]:
    """Resolve file paths — supports directories and globs."""
    files = []
    for p in paths:
        if os.path.isdir(p):
            for ext in ("*.txt", "*.md", "*.csv"):
                files.extend(glob.glob(os.path.join(p, ext)))
        elif os.path.isfile(p):
            files.append(p)
        else:
            expanded = glob.glob(p)
            files.extend(expanded)
    if not files:
        print(f"ERROR: No documents found in {paths}")
        sys.exit(1)
    return sorted(set(files))


def interactive_loop(coordinator: MultiAgentCoordinator, log_path: str | None):
    """Run an interactive Q&A session."""
    results_log = []
    print("\n" + "=" * 60)
    print("Multi-Agent Document Q&A — Interactive Mode")
    print("Type your question, or 'quit' to exit.")
    print("=" * 60 + "\n")

    while True:
        try:
            question = input("Q: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not question or question.lower() in ("quit", "exit", "q"):
            break

        result = coordinator.query(question)
        print(f"\n{result}\n")

        results_log.append({
            "query": result.query,
            "answer": result.answer,
            "summary": result.summary,
            "sources": result.sources,
            "num_chunks": len(result.retrieved_chunks),
            "top_score": result.retrieved_chunks[0]["score"] if result.retrieved_chunks else None,
            "timestamp": datetime.now().isoformat(),
        })

    # Save query log
    if results_log and log_path:
        os.makedirs(os.path.dirname(log_path) if os.path.dirname(log_path) else ".", exist_ok=True)
        with open(log_path, "w") as f:
            json.dump(results_log, f, indent=2)
        print(f"Query log saved to {log_path}")

    return results_log


def main():
    parser = argparse.ArgumentParser(description="Multi-Agent Document Q&A")
    parser.add_argument("--docs", nargs="+", help="Document files or directories to ingest")
    parser.add_argument("--load-store", type=str, help="Path to a saved FAISS vector store")
    parser.add_argument("--save-store", type=str, default="vectorstore", help="Where to save the vector store")
    parser.add_argument("--query", type=str, help="Single query (non-interactive mode)")
    parser.add_argument("--log", type=str, default="logs/queries.json", help="Path for query log")
    parser.add_argument("--model", type=str, default=None, help="Ollama model name")
    parser.add_argument("--top-k", type=int, default=5, help="Number of chunks to retrieve")
    parser.add_argument("--chunk-size", type=int, default=500, help="Text chunk size")
    args = parser.parse_args()

    # Build config
    config = AgentConfig()
    if args.model:
        config.model_name = args.model
        config.embedding_model = args.model
    config.top_k = args.top_k
    config.chunk_size = args.chunk_size
    config.vectorstore_path = args.save_store

    coordinator = MultiAgentCoordinator(config)

    # Ingest or load
    if args.load_store:
        coordinator.load_vectorstore(args.load_store)
    elif args.docs:
        files = find_documents(args.docs)
        print(f"Ingesting {len(files)} document(s): {[os.path.basename(f) for f in files]}")
        coordinator.ingest(file_paths=files)
        coordinator.ingester.save(args.save_store)
    else:
        print("ERROR: Provide --docs or --load-store")
        sys.exit(1)

    # Query
    if args.query:
        result = coordinator.query(args.query)
        print(f"\n{result}")
    else:
        interactive_loop(coordinator, args.log)


if __name__ == "__main__":
    main()
