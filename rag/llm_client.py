"""
Ollama LLM client — native REST API calls, no framework dependency.

Endpoint: POST http://localhost:11434/api/generate
Ref: https://github.com/ollama/ollama/blob/main/docs/api.md
"""
import os

import requests

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")


class OllamaConnectionError(Exception):
    """Raised when the Ollama server is unreachable."""
    pass


class OllamaModelError(Exception):
    """Raised when the requested model is not available."""
    pass


def call_ollama(payload: dict) -> str:
    """
    Send a generate request to the Ollama REST API.

    Args:
        payload: Dict with model, prompt, stream, options keys
                 (output of prompt_builder.assemble_ollama_payload).

    Returns:
        The generated text response.

    Raises:
        OllamaConnectionError: If Ollama is not reachable.
        OllamaModelError: If the model is not found.
    """
    url = f"{OLLAMA_HOST}/api/generate"

    try:
        response = requests.post(url, json=payload, timeout=120)
    except Exception as e:
        raise OllamaConnectionError(
            f"Ollama unreachable at {OLLAMA_HOST}. "
            f"Ensure Ollama is running with 'ollama serve'. Error: {e}"
        )

    if response.status_code == 404:
        model = payload.get("model", "unknown")
        raise OllamaModelError(
            f"Model '{model}' not found. Pull it with: ollama pull {model}"
        )

    response.raise_for_status()
    return response.json()["response"]


def check_ollama_health() -> bool:
    """
    Check if Ollama is running and reachable.

    Returns:
        True if reachable, False otherwise.
    """
    try:
        response = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=5)
        return response.status_code == 200
    except Exception:
        return False
