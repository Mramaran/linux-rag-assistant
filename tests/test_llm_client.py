"""Tests for the Ollama LLM client."""
import pytest
from unittest.mock import patch, MagicMock


def test_call_ollama_sends_correct_request():
    """Should POST to the Ollama generate endpoint."""
    from rag.llm_client import call_ollama

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"response": "Use df -h to check disk space."}
    mock_response.raise_for_status = MagicMock()

    with patch("rag.llm_client.requests.post", return_value=mock_response) as mock_post:
        result = call_ollama({"model": "mistral", "prompt": "test", "stream": False})

        mock_post.assert_called_once()
        call_args = mock_post.call_args
        assert "/api/generate" in call_args[0][0]
        assert result == "Use df -h to check disk space."


def test_call_ollama_handles_connection_error():
    """Should raise a descriptive error when Ollama is unreachable."""
    from rag.llm_client import call_ollama, OllamaConnectionError

    with patch("rag.llm_client.requests.post", side_effect=Exception("Connection refused")):
        with pytest.raises(OllamaConnectionError) as exc_info:
            call_ollama({"model": "mistral", "prompt": "test", "stream": False})
        assert "Ollama" in str(exc_info.value)


def test_check_ollama_health_success():
    """Should return True when Ollama is running."""
    from rag.llm_client import check_ollama_health

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {"models": [{"name": "mistral"}]}

    with patch("rag.llm_client.requests.get", return_value=mock_response):
        assert check_ollama_health() is True


def test_check_ollama_health_failure():
    """Should return False when Ollama is unreachable."""
    from rag.llm_client import check_ollama_health

    with patch("rag.llm_client.requests.get", side_effect=Exception("Connection refused")):
        assert check_ollama_health() is False
