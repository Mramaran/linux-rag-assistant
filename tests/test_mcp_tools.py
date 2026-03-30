"""
Test MCP tools in isolation (without running the full MCP server).
We test the tool handler functions directly.
"""
import pytest
from unittest.mock import patch, MagicMock


@pytest.fixture
def mock_collection():
    """A mock ChromaDB collection for tool testing."""
    collection = MagicMock()
    collection.count.return_value = 4

    # Mock query results (for search_command)
    collection.query.return_value = {
        "ids": [["df_desc_000", "du_desc_000"]],
        "documents": [["df displays disk space.", "du estimates file space usage."]],
        "metadatas": [[
            {"command": "df", "section": "DESCRIPTION", "source": "man7.org"},
            {"command": "du", "section": "DESCRIPTION", "source": "man7.org"},
        ]],
        "distances": [[0.1, 0.2]],
    }

    # Mock get results (for lookup_command)
    collection.get.return_value = {
        "ids": ["systemctl_examples_000"],
        "documents": ["systemctl --failed lists all units that failed."],
        "metadatas": [{"command": "systemctl", "section": "EXAMPLES", "source": "man7.org"}],
    }

    return collection


def test_handle_search_command(mock_collection):
    """search_command tool should return relevant chunks."""
    from mcp_server.tools.search_command import handle_search_command

    result = handle_search_command(
        query="check disk space",
        top_k=5,
        collection=mock_collection,
    )

    assert len(result) > 0
    assert result[0]["command"] in ("df", "du")


def test_handle_lookup_command(mock_collection):
    """lookup_command tool should return docs for a specific command."""
    from mcp_server.tools.lookup_command import handle_lookup_command

    result = handle_lookup_command(
        command_name="systemctl",
        section=None,
        collection=mock_collection,
    )

    assert len(result) > 0
    assert result[0]["command"] == "systemctl"


def test_handle_suggest_command(mock_collection):
    """suggest_command tool should call LLM and return suggestions."""
    from mcp_server.tools.suggest_command import handle_suggest_command

    with patch("mcp_server.tools.suggest_command.call_ollama", return_value="Use du -sh /* to find large dirs."):
        result = handle_suggest_command(
            task="free up disk space",
            collection=mock_collection,
        )

        assert "response" in result
        assert "du" in result["response"] or "free" in result["response"].lower()
