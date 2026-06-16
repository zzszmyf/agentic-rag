"""MCP tools for the Agentic RAG system."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from claude_agent_sdk import tool

from .config import RAGConfig
from .vector_store import VectorStore

__all__ = [
    "index_directory",
    "search_documents",
    "list_indexed_documents",
    "get_document_chunks",
    "get_store",
    "set_store",
]

logger = logging.getLogger(__name__)


# Global store instance shared across tools in the same process.
_STORE: VectorStore | None = None


def get_store(config: RAGConfig | None = None) -> VectorStore:
    """Get or create the global vector store."""
    global _STORE
    if _STORE is None:
        _STORE = VectorStore(config or RAGConfig())
    return _STORE


def set_store(store: VectorStore) -> None:
    """Inject a pre-built vector store (useful for tests)."""
    global _STORE
    _STORE = store


@tool(
    "index_directory",
    "Index all supported text files (.txt, .md, .py, etc.) in a directory into the knowledge base.",
    {"directory": str, "recursive": bool},
)
async def index_directory(args: dict[str, Any]) -> dict[str, Any]:
    """Index a directory of documents."""
    directory = Path(args.get("directory", ".")).expanduser().resolve()
    recursive = args.get("recursive", True)
    store = get_store()

    if not directory.exists():
        return {
            "content": [
                {"type": "text", "text": f"Error: directory does not exist: {directory}"}
            ],
            "is_error": True,
        }

    if recursive:
        added = store.add_directory(directory)
    else:
        # Only top-level files
        from .utils import load_text_files, split_text_into_chunks

        files = {
            p: p.read_text(encoding="utf-8", errors="ignore")
            for p in directory.iterdir()
            if p.is_file()
        }
        added = 0
        for path, text in files.items():
            added += store.add_document(path, text)

    stats = store.stats()
    return {
        "content": [
            {
                "type": "text",
                "text": (
                    f"Indexed {added} new chunks from {directory}.\n"
                    f"Store stats: {json.dumps(stats, indent=2, default=str)}"
                ),
            }
        ]
    }


@tool(
    "search_documents",
    "Search the knowledge base for chunks semantically similar to a query.",
    {"query": str, "top_k": int},
)
async def search_documents(args: dict[str, Any]) -> dict[str, Any]:
    """Search indexed documents."""
    query = args.get("query", "")
    top_k = args.get("top_k", 5)
    store = get_store()

    if store.is_empty:
        return {
            "content": [
                {
                    "type": "text",
                    "text": (
                        "The knowledge base is empty. Use index_directory first to add documents."
                    ),
                }
            ],
            "is_error": True,
        }

    results = store.search(query, top_k=top_k)
    if not results:
        return {
            "content": [
                {"type": "text", "text": "No relevant documents found for the query."}
            ]
        }

    lines: list[str] = []
    for rank, res in enumerate(results, 1):
        lines.append(
            f"[{rank}] score={res.score:.4f} source={res.chunk.source} "
            f"chunk={res.chunk.chunk_index + 1}/{res.chunk.total_chunks} id={res.chunk.id}"
        )
        lines.append(res.chunk.text)
        lines.append("")

    return {
        "content": [
            {
                "type": "text",
                "text": f"Found {len(results)} relevant chunks:\n\n" + "\n".join(lines),
            }
        ]
    }


@tool(
    "list_indexed_documents",
    "List all documents currently stored in the knowledge base.",
    {},
)
async def list_indexed_documents(args: dict[str, Any]) -> dict[str, Any]:
    """List indexed documents."""
    store = get_store()
    stats = store.stats()
    sources = store.list_sources()
    lines = [
        f"Total chunks: {stats['total_chunks']}",
        f"Total sources: {stats['total_sources']}",
        f"Embedding type: {stats['embedding_type']}",
        "Sources:",
    ]
    for src in sources:
        lines.append(f"  - {src}")
    return {"content": [{"type": "text", "text": "\n".join(lines)}]}


@tool(
    "get_document_chunks",
    "Retrieve all chunks for a specific source file.",
    {"source": str},
)
async def get_document_chunks(args: dict[str, Any]) -> dict[str, Any]:
    """Get all chunks for a specific source."""
    source = Path(args.get("source", "")).expanduser().resolve()
    store = get_store()
    chunks = store.get_chunks(source)
    if not chunks:
        return {
            "content": [
                {"type": "text", "text": f"No chunks found for source: {source}"}
            ],
            "is_error": True,
        }

    lines = [f"Document: {source} ({len(chunks)} chunks)\n"]
    for chunk in chunks:
        lines.append(f"--- chunk {chunk.chunk_index + 1}/{chunk.total_chunks} ---")
        lines.append(chunk.text)
        lines.append("")
    return {"content": [{"type": "text", "text": "\n".join(lines)}]}


