"""
MCP Tool: search_command — semantic search across man pages.

Ref: https://modelcontextprotocol.io/specification/2025-03-26/server/tools
"""
from rag.retriever import retrieve


def handle_search_command(
    query: str,
    top_k: int,
    collection,
) -> list[dict]:
    """
    Execute semantic search and return matching chunks.

    Args:
        query: Natural language question.
        top_k: Number of results.
        collection: ChromaDB collection.

    Returns:
        List of {command, section, text, score} dicts.
    """
    return retrieve(query, collection, top_k=top_k)
