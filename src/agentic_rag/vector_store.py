"""Lightweight vector store with TF-IDF and optional dense embeddings."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import RAGConfig
from .utils import load_text_files, split_text_into_chunks

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """A single document chunk."""

    id: str
    text: str
    source: Path
    chunk_index: int
    total_chunks: int


@dataclass
class SearchResult:
    """Result of a similarity search."""

    chunk: Chunk
    score: float


@dataclass
class VectorStore:
    """In-memory vector store for RAG retrieval.

    Uses sentence-transformers if available, otherwise falls back to
    scikit-learn TF-IDF for lightweight, dependency-free embeddings.
    """

    config: RAGConfig = field(default_factory=RAGConfig)
    chunks: list[Chunk] = field(default_factory=list)
    _embedder: Any | None = field(default=None, repr=False)
    _vectors: np.ndarray | None = field(default=None, repr=False)
    _tfidf: TfidfVectorizer | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self._embedder is None:
            self._embedder = self._load_embedder()

    def _load_embedder(self) -> Any | None:
        """Try to load sentence-transformers; return None on failure."""
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.config.embedding_model)
            if self.config.embedding_dim is not None:
                logger.info(
                    "Using sentence-transformers model: %s", self.config.embedding_model
                )
            else:
                logger.info(
                    "Using sentence-transformers model: %s (dim=%s)",
                    self.config.embedding_model,
                    model.get_sentence_embedding_dimension(),
                )
            return model
        except Exception as exc:
            logger.warning(
                "sentence-transformers not available (%s). Falling back to TF-IDF.",
                exc,
            )
            return None

    @property
    def is_dense(self) -> bool:
        """Whether the store is using dense (neural) embeddings."""
        return self._embedder is not None

    @property
    def is_empty(self) -> bool:
        """Whether the store has no indexed chunks."""
        return len(self.chunks) == 0

    def _embed(self, texts: list[str]) -> np.ndarray:
        if self._embedder is not None:
            return np.asarray(self._embedder.encode(texts, show_progress_bar=False))

        if self._tfidf is None:
            self._tfidf = TfidfVectorizer(stop_words="english", max_features=20000)
            if not texts:
                return np.zeros((0, 0))
            return self._tfidf.fit_transform(texts).toarray()

        if not self._tfidf.vocabulary_:
            # Nothing was fit yet; fit on the incoming query texts.
            return self._tfidf.fit_transform(texts).toarray()
        return self._tfidf.transform(texts).toarray()

    def add_directory(self, directory: Path | str) -> int:
        """Index all supported text files in a directory.

        Args:
            directory: Directory to index.

        Returns:
            Number of chunks added.
        """
        directory = Path(directory).resolve()
        files = load_text_files(directory)
        if not files:
            logger.warning("No supported text files found in %s", directory)
            return 0

        new_chunks: list[Chunk] = []
        for path, text in files.items():
            raw_chunks = split_text_into_chunks(
                text, self.config.chunk_size, self.config.chunk_overlap
            )
            if not raw_chunks:
                continue
            for idx, raw in enumerate(raw_chunks):
                chunk_id = f"{path.name}#{idx}"
                new_chunks.append(
                    Chunk(
                        id=chunk_id,
                        text=raw,
                        source=path,
                        chunk_index=idx,
                        total_chunks=len(raw_chunks),
                    )
                )

        if not new_chunks:
            return 0

        self.chunks.extend(new_chunks)
        self._rebuild_index()
        logger.info(
            "Indexed %d chunks from %d files in %s",
            len(new_chunks),
            len(files),
            directory,
        )
        return len(new_chunks)

    def add_document(self, source: Path | str, text: str) -> int:
        """Index a single document string.

        Args:
            source: Logical source identifier/path.
            text: Document text.

        Returns:
            Number of chunks added.
        """
        source = Path(source)
        raw_chunks = split_text_into_chunks(
            text, self.config.chunk_size, self.config.chunk_overlap
        )
        if not raw_chunks:
            return 0

        new_chunks = [
            Chunk(
                id=f"{source.name}#{idx}",
                text=raw,
                source=source,
                chunk_index=idx,
                total_chunks=len(raw_chunks),
            )
            for idx, raw in enumerate(raw_chunks)
        ]
        self.chunks.extend(new_chunks)
        self._rebuild_index()
        return len(new_chunks)

    def _rebuild_index(self) -> None:
        """Rebuild the dense/sparse vector matrix for all chunks."""
        if not self.chunks:
            self._vectors = None
            return
        texts = [chunk.text for chunk in self.chunks]
        if self._embedder is None and self._tfidf is not None:
            # TF-IDF: keep the existing vocabulary and refit only if needed.
            self._vectors = self._tfidf.fit_transform(texts).toarray()
        else:
            self._vectors = self._embed(texts)

    def search(self, query: str, top_k: int | None = None) -> list[SearchResult]:
        """Search the vector store for chunks similar to the query.

        Args:
            query: Query text.
            top_k: Number of results to return (defaults to config.top_k).

        Returns:
            Ranked list of search results.
        """
        if self.is_empty or self._vectors is None:
            return []

        top_k = top_k or self.config.top_k
        query_vec = self._embed([query])
        if query_vec.shape[1] != self._vectors.shape[1]:
            logger.error(
                "Query vector dimension %d does not match index dimension %d",
                query_vec.shape[1],
                self._vectors.shape[1],
            )
            return []

        scores = cosine_similarity(query_vec, self._vectors)[0]
        ranked = sorted(
            ((float(score), idx) for idx, score in enumerate(scores)),
            key=lambda x: x[0],
            reverse=True,
        )

        results: list[SearchResult] = []
        for score, idx in ranked[:top_k]:
            if score < self.config.similarity_threshold:
                continue
            results.append(SearchResult(chunk=self.chunks[idx], score=score))
        return results

    def list_sources(self) -> list[str]:
        """Return a list of unique indexed source paths."""
        return sorted({str(chunk.source) for chunk in self.chunks})

    def get_chunks(self, source: str | Path) -> list[Chunk]:
        """Return all chunks for a given source path."""
        source = Path(source)
        return [chunk for chunk in self.chunks if chunk.source == source]

    def stats(self) -> dict[str, Any]:
        """Return store statistics."""
        return {
            "total_chunks": len(self.chunks),
            "total_sources": len(self.list_sources()),
            "embedding_type": "dense" if self.is_dense else "tfidf",
            "embedding_model": self.config.embedding_model if self.is_dense else None,
        }
