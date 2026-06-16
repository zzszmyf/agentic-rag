# Agentic RAG

A minimal but complete Agentic RAG system built on the [Claude Agent SDK for Python](https://platform.claude.com/docs/en/agent-sdk/python).

The agent can:

- Index local documents into a vector store.
- Decide when retrieval is needed.
- Reformulate and retry searches.
- Read specific files in full.
- Synthesize answers with citations.

## Project Structure

```
agentic_rag/
├── src/agentic_rag/
│   ├── __init__.py
│   ├── __main__.py      # CLI entry point
│   ├── agent.py         # AgenticRAG wrapper around ClaudeSDKClient
│   ├── config.py        # Configuration dataclass
│   ├── tools.py         # MCP tools (index, search, list, retrieve)
│   ├── vector_store.py  # In-memory vector store (dense + TF-IDF fallback)
│   └── utils.py         # Text chunking and file loading helpers
├── data/sample_docs/    # Example documents to query
├── pyproject.toml
├── requirements.txt
└── .env.example
```

## Setup

1. Create a virtual environment and install dependencies:

```bash
cd agentic_rag
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Set your API credentials.

For **Anthropic**:

```bash
export ANTHROPIC_API_KEY=sk-ant-xxxxx
```

For **DeepSeek (Anthropic-compatible endpoint)**:

```bash
export ANTHROPIC_BASE_URL=https://api.deepseek.com/anthropic
export ANTHROPIC_API_KEY=<your-deepseek-key>
export ANTHROPIC_AUTH_TOKEN=<your-deepseek-key>
export ANTHROPIC_MODEL=deepseek-v4-pro
export ANTHROPIC_DEFAULT_OPUS_MODEL=deepseek-v4-pro
export ANTHROPIC_DEFAULT_SONNET_MODEL=deepseek-v4-pro
export ANTHROPIC_DEFAULT_HAIKU_MODEL=deepseek-v4-flash
export CLAUDE_CODE_SUBAGENT_MODEL=deepseek-v4-flash
export CLAUDE_CODE_EFFORT_LEVEL=max
```

Or copy `.env.example` to `.env` and fill it in.

3. (Optional) Install sentence-transformers for better embeddings:

```bash
pip install sentence-transformers>=2.5.0
```

If not installed, the system falls back to scikit-learn TF-IDF.

## Usage

### Interactive mode

```bash
python -m agentic_rag
```

### Single query

```bash
python -m agentic_rag --query "What is Agentic RAG?" --index
```

### Index a custom directory

```bash
python -m agentic_rag --data-dir /path/to/docs --query "Summarize these documents" --index
```

### Options

- `--data-dir PATH`: directory to auto-index
- `--model MODEL`: model alias (`sonnet`, `opus`, `haiku`)
- `--top-k N`: number of chunks to retrieve per search
- `--index`: explicitly index the data directory before the query
- `--query TEXT`: run one query and exit

## How It Works

1. `vector_store.py` chunks text and stores vector embeddings.
2. `tools.py` exposes MCP tools (`index_directory`, `search_documents`, etc.).
3. `agent.py` creates a `ClaudeSDKClient` with a system prompt that tells Claude to reason about retrieval.
4. `__main__.py` wires everything together and provides the CLI.

## Extending

- Add new MCP tools in `tools.py`.
- Swap the embedding model in `config.py` or via `EMBEDDING_MODEL`.
- Persist the vector store by replacing `VectorStore` with a database-backed implementation.
