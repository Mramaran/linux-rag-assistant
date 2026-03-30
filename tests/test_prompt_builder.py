"""Tests for the prompt builder."""
import pytest


def test_build_prompt_includes_system_instruction():
    """Prompt should contain the grounding instruction."""
    from rag.prompt_builder import build_prompt

    chunks = [
        {"command": "df", "section": "DESCRIPTION", "text": "df displays disk space.", "score": 0.9},
    ]
    prompt = build_prompt("check disk space", chunks)

    assert "Answer ONLY using the provided" in prompt["system"]
    assert "I don't have documentation" in prompt["system"]


def test_build_prompt_includes_context():
    """Prompt should include retrieved chunk text with source labels."""
    from rag.prompt_builder import build_prompt

    chunks = [
        {"command": "df", "section": "DESCRIPTION", "text": "df displays disk space.", "score": 0.9},
        {"command": "du", "section": "EXAMPLES", "text": "du -sh /home", "score": 0.7},
    ]
    prompt = build_prompt("check disk space", chunks)

    assert "df | DESCRIPTION" in prompt["context"]
    assert "du | EXAMPLES" in prompt["context"]
    assert "df displays disk space." in prompt["context"]


def test_build_prompt_includes_query():
    """Prompt should include the user's original query."""
    from rag.prompt_builder import build_prompt

    chunks = [{"command": "ls", "section": "NAME", "text": "ls - list dir", "score": 0.8}]
    prompt = build_prompt("list files", chunks)

    assert prompt["query"] == "list files"


def test_build_prompt_empty_context():
    """Should handle empty chunk list gracefully."""
    from rag.prompt_builder import build_prompt

    prompt = build_prompt("something weird", [])

    assert prompt["context"] == ""
    assert prompt["query"] == "something weird"


def test_assemble_ollama_payload():
    """Should produce valid Ollama API payload with mistral model."""
    from rag.prompt_builder import build_prompt, assemble_ollama_payload

    chunks = [{"command": "df", "section": "DESCRIPTION", "text": "df displays disk.", "score": 0.9}]
    prompt = build_prompt("disk space", chunks)
    payload = assemble_ollama_payload(prompt)

    assert payload["model"] == "mistral"
    assert "stream" in payload
    assert payload["stream"] is False
    assert "Answer ONLY" in payload["prompt"]
    assert "disk space" in payload["prompt"]
