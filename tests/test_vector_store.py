"""Smoke tests for the vector store and tools."""

import pytest

from agentic_rag import RAGConfig, VectorStore
from agentic_rag.tools import (
    get_document_chunks,
    index_directory,
    list_indexed_documents,
    search_documents,
    set_store,
)


@pytest.fixture
def store(tmp_path):
    s = VectorStore(RAGConfig())
    set_store(s)
    return s


@pytest.mark.anyio
async def test_index_and_search(store, tmp_path):
    doc = tmp_path / "hello.txt"
    doc.write_text("Agentic RAG is a powerful pattern for retrieval augmented generation.")

    result = await index_directory.handler({"directory": str(tmp_path), "recursive": True})
    assert not result.get("is_error", False)
    assert "Indexed" in result["content"][0]["text"]

    result = await search_documents.handler({"query": "Agentic RAG", "top_k": 1})
    assert "Found" in result["content"][0]["text"]
    assert "hello.txt" in result["content"][0]["text"]


@pytest.mark.anyio
async def test_list_and_get(store, tmp_path):
    doc = tmp_path / "note.md"
    doc.write_text("This is a note about Claude Agent SDK.")
    await index_directory.handler({"directory": str(tmp_path), "recursive": True})

    result = await list_indexed_documents.handler({})
    text = result["content"][0]["text"]
    assert "note.md" in text

    result = await get_document_chunks.handler({"source": str(doc)})
    assert "This is a note" in result["content"][0]["text"]
