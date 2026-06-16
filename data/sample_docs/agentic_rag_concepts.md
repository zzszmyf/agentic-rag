# Agentic RAG Concepts

Agentic RAG is a retrieval-augmented generation pattern where the language model actively decides when and what to retrieve.

## Key Differences from Naive RAG

In naive RAG, the user's query is embedded once and the top-k chunks are fed to the model. In agentic RAG:

1. The model can reformulate queries.
2. The model can retrieve, inspect, and retrieve again.
3. The model can choose different retrieval strategies (vector search, web search, direct file read).
4. The model decides when it has enough information to answer.

## Implementation Steps

1. Index documents into a vector store.
2. Expose search tools to the agent.
3. Give the agent a system prompt that instructs it to reason about retrieval.
4. Let the agent iterate until it produces a final answer.

## Evaluation

A good agentic RAG system:

- Cites sources.
- Asks clarifying questions when retrieval is ambiguous.
- Does not hallucinate facts outside the retrieved context.
