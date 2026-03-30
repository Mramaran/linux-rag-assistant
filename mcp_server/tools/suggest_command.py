"""
MCP Tool: suggest_command — full RAG tool (retrieve + generate).

Ref: https://modelcontextprotocol.io/specification/2025-03-26/server/tools
"""
from rag.retriever import retrieve
from rag.prompt_builder import build_prompt, assemble_ollama_payload
from rag.llm_client import call_ollama


def handle_suggest_command(
    task: str,
    collection,
) -> dict:
    """
    Retrieve relevant context and generate command suggestions via LLM.

    Args:
        task: What the user wants to accomplish.
        collection: ChromaDB collection.

    Returns:
        Dict with 'response' key containing LLM-generated suggestions,
        and 'sources' key with the retrieved chunks used as context.
    """
    # Step 1: Retrieve relevant chunks
    chunks = retrieve(task, collection, top_k=5)

    # Step 2: Build grounded prompt
    prompt = build_prompt(task, chunks)

    # Step 3: Call Ollama LLM
    payload = assemble_ollama_payload(prompt)
    response = call_ollama(payload)

    return {
        "response": response,
        "sources": [
            {"command": c["command"], "section": c["section"], "score": c["score"]}
            for c in chunks
        ],
    }
