"""CLI entry point for Agentic RAG."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

import anyio

from .agent import AgenticRAG, format_message
from .config import RAGConfig
from .tools import set_store

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Agentic RAG built on claude-agent-sdk")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory to index automatically on startup.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model alias to use (e.g., sonnet, opus, haiku).",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Single query to run in non-interactive mode.",
    )
    parser.add_argument(
        "--index",
        action="store_true",
        help="Index the data directory before running the query.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of chunks to retrieve per search.",
    )
    return parser.parse_args()


async def run_query(agent: AgenticRAG, query: str) -> None:
    """Run a single query and print the streamed output."""
    print(f"\n>>> {query}\n")
    async for message in agent.ask(query):
        formatted = format_message(message)
        if formatted:
            print(formatted)
    print()


async def interactive_loop(agent: AgenticRAG) -> None:
    """Run an interactive Q&A loop."""
    print("Agentic RAG ready. Type your question or 'quit'/'exit' to stop.\n")
    while True:
        try:
            query_text = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if not query_text or query_text.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break
        await run_query(agent, query_text)


async def main_async() -> int:
    args = parse_args()

    # Validate API key
    if not os.getenv("ANTHROPIC_API_KEY"):
        logger.error(
            "ANTHROPIC_API_KEY is not set. Please set it in your environment or .env file."
        )
        return 1

    config_kwargs: dict[str, object] = {}
    if args.model:
        config_kwargs["model"] = args.model
    if args.top_k is not None:
        config_kwargs["top_k"] = args.top_k
    if args.data_dir:
        config_kwargs["data_dir"] = args.data_dir.resolve()

    config = RAGConfig(**config_kwargs)
    agent = AgenticRAG(config)

    # Share the agent's store with the MCP tools so they operate on the same index.
    set_store(agent.store)

    data_dir = args.data_dir or config.data_dir
    if args.index and data_dir.exists():
        logger.info("Indexing directory: %s", data_dir)
        added = await agent.index_directory(data_dir)
        logger.info("Indexed %d chunks", added)
    elif args.query and data_dir.exists():
        # If the user asks a single question, auto-index if the store is empty.
        if agent.store.is_empty:
            logger.info("Auto-indexing directory: %s", data_dir)
            await agent.index_directory(data_dir)

    if args.query:
        await run_query(agent, args.query)
    else:
        await interactive_loop(agent)

    return 0


def main() -> int:
    return anyio.run(main_async)


if __name__ == "__main__":
    sys.exit(main())
