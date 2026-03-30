"""
Construct grounded prompts for the Ollama LLM.

The prompt enforces the core RAG constraint: the LLM must answer ONLY
from the provided man page context, never from training data.

Ollama API ref: https://github.com/ollama/ollama/blob/main/docs/api.md
"""
import os

DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "mistral")

SYSTEM_PROMPT = (
    "You are a Linux command assistant. Answer ONLY using the provided man page "
    "context below. If the context does not contain the answer, respond with: "
    "'I don't have documentation for that.' Always cite the command name and the "
    "section (e.g., systemctl(1) EXAMPLES) in your response."
)


def build_prompt(query: str, chunks: list[dict]) -> dict:
    """
    Build a structured prompt from query and retrieved chunks.

    Args:
        query: The user's natural language question.
        chunks: List of retrieved chunk dicts (command, section, text, score).

    Returns:
        Dict with keys: system, context, query.
    """
    context_parts = []
    for chunk in chunks:
        label = f"--- Source: {chunk['command']} | {chunk['section']} ---"
        context_parts.append(f"{label}\n{chunk['text']}")

    return {
        "system": SYSTEM_PROMPT,
        "context": "\n\n".join(context_parts),
        "query": query,
    }


def assemble_ollama_payload(prompt: dict, model: str = DEFAULT_MODEL) -> dict:
    """
    Assemble the full Ollama REST API payload.

    Ref: https://github.com/ollama/ollama/blob/main/docs/api.md#generate-a-completion

    Args:
        prompt: Dict from build_prompt() with system, context, query.
        model: Ollama model name (default from OLLAMA_MODEL env var).

    Returns:
        Dict ready to POST to http://localhost:11434/api/generate
    """
    full_prompt = f"{prompt['system']}\n\n"
    if prompt["context"]:
        full_prompt += f"CONTEXT:\n{prompt['context']}\n\n"
    full_prompt += f"USER QUESTION:\n{prompt['query']}"

    return {
        "model": model,
        "prompt": full_prompt,
        "stream": False,
        "options": {
            "temperature": 0.3,
            "top_p": 0.9,
        },
    }
