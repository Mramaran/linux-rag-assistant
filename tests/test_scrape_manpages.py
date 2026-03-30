"""Tests for the man page scraper (web-based, works on any OS)."""
import os
import pytest
from unittest.mock import patch, MagicMock


SAMPLE_HTML = """
<html><body>
<pre>
NAME
       echo - display a line of text

SYNOPSIS
       echo [SHORT-OPTION]... [STRING]...

DESCRIPTION
       Echo the STRING(s) to standard output.
</pre>
</body></html>
"""


def test_parse_manpage_html():
    """Should extract plain text from man page HTML."""
    from scripts.scrape_manpages import parse_manpage_html

    text = parse_manpage_html(SAMPLE_HTML)

    assert "echo" in text
    assert "DESCRIPTION" in text
    assert "Echo the STRING" in text
    # Should not contain HTML tags
    assert "<pre>" not in text


def test_scrape_command_creates_file(tmp_path):
    """scrape_command should create a .txt file for a valid command."""
    from scripts.scrape_manpages import scrape_command

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.text = SAMPLE_HTML

    with patch("scripts.scrape_manpages.requests.get", return_value=mock_response):
        result = scrape_command("echo", str(tmp_path))

    output_file = tmp_path / "echo.txt"
    assert output_file.exists(), "Man page file was not created"
    assert output_file.stat().st_size > 0, "Man page file is empty"
    assert result is True


def test_scrape_command_handles_404(tmp_path):
    """scrape_command should return False for non-existent commands."""
    from scripts.scrape_manpages import scrape_command

    mock_response = MagicMock()
    mock_response.status_code = 404

    with patch("scripts.scrape_manpages.requests.get", return_value=mock_response):
        result = scrape_command("nonexistent_cmd_xyz", str(tmp_path))

    assert result is False


def test_scrape_commands(tmp_path):
    """scrape_commands should handle a list of commands."""
    from scripts.scrape_manpages import scrape_commands

    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.text = SAMPLE_HTML

    with patch("scripts.scrape_manpages.requests.get", return_value=mock_response):
        results = scrape_commands(["echo", "ls"], str(tmp_path))

    assert results["echo"] is True
    assert results["ls"] is True
    assert (tmp_path / "echo.txt").exists()
    assert (tmp_path / "ls.txt").exists()
