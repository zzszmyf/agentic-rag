"""Configuration for the Agentic RAG system."""

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RAGConfig:
    """Configuration for the RAG pipeline."""

    # LLM
    model: str = field(default_factory=lambda: os.getenv("MODEL", "sonnet"))

    # Embeddings
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )
    embedding_dim: int | None = None

    # Chunking
    chunk_size: int = field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "512")))
    chunk_overlap: int = field(
        default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "64"))
    )

    # Retrieval
    top_k: int = field(default_factory=lambda: int(os.getenv("TOP_K", "5")))
    similarity_threshold: float = field(
        default_factory=lambda: float(os.getenv("SIMILARITY_THRESHOLD", "0.0"))
    )

    # Paths
    data_dir: Path = field(
        default_factory=lambda: Path(os.getenv("DATA_DIR", "data/sample_docs")).resolve()
    )

    # Agent options
    max_turns: int = field(
        default_factory=lambda: int(os.getenv("MAX_TURNS", "30"))
    )
    allowed_tools: list[str] = field(
        default_factory=lambda: [
            "mcp__rag__index_directory",
            "mcp__rag__search_documents",
            "mcp__rag__list_indexed_documents",
            "mcp__rag__get_document_chunks",
            "Read",
            "Bash",
        ]
    )
