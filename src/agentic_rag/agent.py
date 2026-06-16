"""Agentic RAG agent built on claude-agent-sdk."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from pathlib import Path

from claude_agent_sdk import (
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ContentBlock,
    ResultMessage,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    AssistantMessage,
    UserMessage,
    create_sdk_mcp_server,
)

from .config import RAGConfig
from .tools import (
    get_document_chunks,
    index_directory,
    list_indexed_documents,
    search_documents,
)
from .vector_store import VectorStore

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an Agentic RAG assistant. Your job is to answer user questions accurately by reasoning about whether you need to retrieve information, what to retrieve, and how to synthesize a final answer.

Follow this loop until you are confident:

1.  **Understand the question.** Restate what the user wants and what domain it belongs to.
2.  **Decide whether retrieval is needed.** If the question is about facts, code, documentation, or anything outside your training cutoff, retrieve it.
3.  **Choose the right retrieval action.**
    -   If the user refers to local documents or asks about the project, use `search_documents` or `index_directory`.
    -   If the knowledge base seems empty, use `list_indexed_documents` to confirm, then `index_directory` to add documents.
    -   If you need the full text of a specific document, use `get_document_chunks`.
4.  **Iterate.** If the first search is insufficient, reformulate the query and search again. You may search multiple times with different queries.
5.  **Synthesize.** Once you have enough context, answer the user's question concisely. Cite sources by mentioning the file name and chunk id when possible.

Available RAG tools:
- `index_directory`: index text files in a directory into the knowledge base.
- `search_documents`: semantic search over the knowledge base.
- `list_indexed_documents`: show what is currently indexed.
- `get_document_chunks`: retrieve the full chunks of a specific indexed file.

Rules:
- Do not make up facts that should come from documents.
- If no relevant context is found, say so clearly.
- Keep answers focused and cite your sources.
"""


def _make_rag_server() -> object:
    """Create the in-process MCP server exposing RAG tools."""
    return create_sdk_mcp_server(
        name="rag",
        version="0.1.0",
        tools=[
            index_directory,
            search_documents,
            list_indexed_documents,
            get_document_chunks,
        ],
    )


class AgenticRAG:
    """Agentic RAG interface powered by Claude Code."""

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or RAGConfig()
        self.store = VectorStore(self.config)

    def build_options(self) -> ClaudeAgentOptions:
        """Build ClaudeAgentOptions for the RAG agent."""
        return ClaudeAgentOptions(
            system_prompt=SYSTEM_PROMPT,
            model=self.config.model,
            max_turns=self.config.max_turns,
            mcp_servers={"rag": _make_rag_server()},
            allowed_tools=self.config.allowed_tools,
            permission_mode="acceptEdits",
        )

    async def index_directory(self, directory: Path | str) -> int:
        """Convenience method to index a directory into the vector store.

        Note: this mutates the same store the agent tools see, so the agent
        can immediately search newly indexed documents.
        """
        return self.store.add_directory(directory)

    async def ask(
        self, question: str
    ) -> AsyncIterator[AssistantMessage | UserMessage | ResultMessage]:
        """Ask the agent a question and stream back messages."""
        options = self.build_options()
        async with ClaudeSDKClient(options=options) as client:
            await client.query(question)
            async for message in client.receive_response():
                yield message


def format_message(message: AssistantMessage | UserMessage | ResultMessage) -> str:
    """Format a message for console output."""
    lines: list[str] = []
    if isinstance(message, AssistantMessage):
        for block in message.content:
            if isinstance(block, TextBlock):
                lines.append(f"Assistant: {block.text}")
            elif isinstance(block, ToolUseBlock):
                lines.append(f"Tool call: {block.name}({block.input})")
    elif isinstance(message, UserMessage):
        for block in message.content:
            if isinstance(block, TextBlock):
                lines.append(f"User: {block.text}")
            elif isinstance(block, ToolResultBlock):
                text = block.content or ""
                if isinstance(text, list):
                    text = "\n".join(str(item) for item in text)
                lines.append(f"Tool result: {text[:500]}{'...' if len(text) > 500 else ''}")
    elif isinstance(message, ResultMessage):
        if message.total_cost_usd:
            lines.append(f"Cost: ${message.total_cost_usd:.6f}")
    return "\n".join(lines)
