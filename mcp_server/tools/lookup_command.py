"""
MCP Tool: lookup_command — retrieve docs for a specific command by name.

Ref: https://modelcontextprotocol.io/specification/2025-03-26/server/tools
"""
from rag.retriever import retrieve_by_command


def handle_lookup_command(
    command_name: str,
    section: str | None,
    collection,
) -> list[dict]:
    """
    Retrieve all chunks for a specific command, optionally filtered by section.

    Args:
        command_name: Exact Linux command name.
        section: Optional section name (e.g., "EXAMPLES").
        collection: ChromaDB collection.

    Returns:
        List of {command, section, text} dicts.
    """
    return retrieve_by_command(command_name, collection, section=section)
