"""
Retriever: queries ChromaDB for relevant man page chunks.

Two retrieval patterns:
1. Semantic search (cosine similarity) — for natural language queries
2. Metadata filter — for exact command lookup

Ref: https://docs.trychroma.com/docs/collections/configure#configuring-chroma-collections
"""
import os

import chromadb

DEFAULT_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "5"))
DEFAULT_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.3"))


def retrieve(
    query: str,
    collection: chromadb.Collection,
    top_k: int = DEFAULT_TOP_K,
    threshold: float = DEFAULT_THRESHOLD,
) -> list[dict]:
    """
    Semantic search: embed the query and find the most similar man page chunks.

    Args:
        query: Natural language question (e.g., "check disk space").
        collection: ChromaDB collection with embedded man page chunks.
        top_k: Number of results to return.
        threshold: Minimum similarity score (0.0-1.0). Lower = more permissive.

    Returns:
        List of result dicts: {command, section, text, score}.
    """
    results = collection.query(
        query_texts=[query],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    output = []
    for i in range(len(results["ids"][0])):
        # ChromaDB returns cosine *distance* (0 = identical). Convert to similarity.
        distance = results["distances"][0][i]
        similarity = 1.0 - distance

        if similarity < threshold:
            continue

        output.append({
            "command": results["metadatas"][0][i]["command"],
            "section": results["metadatas"][0][i]["section"],
            "text": results["documents"][0][i],
            "score": round(similarity, 4),
        })

    return output


def retrieve_by_command(
    command_name: str,
    collection: chromadb.Collection,
    section: str | None = None,
) -> list[dict]:
    """
    Direct lookup: retrieve all chunks for a specific command by metadata filter.

    Args:
        command_name: Exact command name (e.g., "systemctl").
        collection: ChromaDB collection.
        section: Optional section filter (e.g., "EXAMPLES").

    Returns:
        List of result dicts: {command, section, text}.
    """
    where_filter = {"command": command_name}
    if section:
        where_filter = {"$and": [{"command": command_name}, {"section": section}]}

    results = collection.get(
        where=where_filter,
        include=["documents", "metadatas"],
    )

    output = []
    for i in range(len(results["ids"])):
        output.append({
            "command": results["metadatas"][i]["command"],
            "section": results["metadatas"][i]["section"],
            "text": results["documents"][i],
        })

    return output
