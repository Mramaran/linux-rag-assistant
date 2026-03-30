"""
MCP Resource: command://list — lists all indexed commands.

Ref: https://modelcontextprotocol.io/specification/2025-03-26/server/resources
"""


def handle_command_list(collection) -> list[dict]:
    """
    List all unique commands in the ChromaDB collection.

    Args:
        collection: ChromaDB collection.

    Returns:
        List of {name, sections_available} dicts.
    """
    # Get all metadatas to extract unique commands
    all_data = collection.get(include=["metadatas"])

    commands = {}
    for meta in all_data["metadatas"]:
        cmd = meta["command"]
        section = meta["section"]
        if cmd not in commands:
            commands[cmd] = set()
        commands[cmd].add(section)

    return [
        {"name": cmd, "sections_available": sorted(list(sections))}
        for cmd, sections in sorted(commands.items())
    ]
