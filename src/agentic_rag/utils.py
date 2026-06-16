"""Utility helpers for the Agentic RAG system."""

from __future__ import annotations

import re
from pathlib import Path


def split_text_into_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping chunks by word count.

    Args:
        text: The text to split.
        chunk_size: Target number of words per chunk.
        overlap: Number of words to overlap between chunks.

    Returns:
        A list of text chunks.
    """
    words = re.split(r"\s+", text.strip())
    if not words or words == [""]:
        return []

    step = max(1, chunk_size - overlap)
    chunks: list[str] = []
    for i in range(0, len(words), step):
        chunk_words = words[i : i + chunk_size]
        chunks.append(" ".join(chunk_words))
        if i + chunk_size >= len(words):
            break
    return chunks


def load_text_files(directory: Path) -> dict[Path, str]:
    """Load all supported text files from a directory recursively.

    Args:
        directory: Directory to scan.

    Returns:
        Mapping from file path to file content.
    """
    supported = {".txt", ".md", ".rst", ".py", ".js", ".ts", ".json", ".yaml", ".yml"}
    results: dict[Path, str] = {}
    if not directory.exists():
        return results
    for path in directory.rglob("*"):
        if path.is_file() and path.suffix.lower() in supported:
            try:
                results[path] = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
    return results
