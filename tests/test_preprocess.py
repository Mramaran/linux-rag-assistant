"""Tests for the man page preprocessor and chunker."""
import json
import pytest


SAMPLE_MANPAGE = """NAME
       systemctl - Control the systemd system and service manager

SYNOPSIS
       systemctl [OPTIONS...] COMMAND [UNIT...]

DESCRIPTION
       systemctl may be used to introspect and control the state of the
       "systemd" system and service manager. Please refer to systemd(1)
       for an introduction into the basic concepts and functionality this
       tool manages.

OPTIONS
       -t, --type=TYPE
              The argument should be a comma-separated list of unit types
              such as service and socket.

       --state=STATE
              The argument should be a comma-separated list of unit LOAD,
              SUB, or ACTIVE states.

EXAMPLES
       systemctl start foo.service
              Start the foo.service unit.

       systemctl --failed
              List all units that failed to start.
"""


def test_split_sections():
    """Should split man page text into named sections."""
    from scripts.preprocess import split_sections

    sections = split_sections(SAMPLE_MANPAGE)

    assert "NAME" in sections
    assert "DESCRIPTION" in sections
    assert "OPTIONS" in sections
    assert "EXAMPLES" in sections
    assert "systemctl" in sections["NAME"]


def test_chunk_text_respects_max_tokens():
    """Chunks should not exceed max_tokens."""
    from scripts.preprocess import chunk_text

    long_text = "word " * 1000  # ~1000 tokens
    chunks = chunk_text(long_text, max_tokens=400, overlap_tokens=50)

    for chunk in chunks:
        word_count = len(chunk.split())
        assert word_count <= 450  # some tolerance for overlap


def test_chunk_text_has_overlap():
    """Consecutive chunks should share overlap tokens."""
    from scripts.preprocess import chunk_text

    text = " ".join([f"word{i}" for i in range(100)])
    chunks = chunk_text(text, max_tokens=30, overlap_tokens=10)

    assert len(chunks) >= 2
    # Last words of chunk 0 should appear in start of chunk 1
    chunk0_words = chunks[0].split()
    chunk1_words = chunks[1].split()
    overlap = set(chunk0_words[-10:]) & set(chunk1_words[:15])
    assert len(overlap) > 0, "Chunks should have overlapping content"


def test_process_manpage_produces_chunk_records():
    """process_manpage should return list of chunk dicts with required fields."""
    from scripts.preprocess import process_manpage

    chunks = process_manpage("systemctl", SAMPLE_MANPAGE)

    assert len(chunks) > 0
    for chunk in chunks:
        assert "id" in chunk
        assert "command" in chunk
        assert "section" in chunk
        assert "text" in chunk
        assert "source" in chunk
        assert "token_count" in chunk
        assert chunk["command"] == "systemctl"
        assert chunk["token_count"] > 0


def test_process_manpage_chunk_ids_are_unique():
    """All chunk IDs must be unique."""
    from scripts.preprocess import process_manpage

    chunks = process_manpage("systemctl", SAMPLE_MANPAGE)
    ids = [c["id"] for c in chunks]
    assert len(ids) == len(set(ids)), "Chunk IDs must be unique"


def test_write_chunks_to_jsonl(tmp_path):
    """Should write chunks as newline-delimited JSON."""
    from scripts.preprocess import process_manpage, write_chunks_jsonl

    chunks = process_manpage("systemctl", SAMPLE_MANPAGE)
    output_file = tmp_path / "chunks.jsonl"

    write_chunks_jsonl(chunks, str(output_file))

    lines = output_file.read_text().strip().split("\n")
    assert len(lines) == len(chunks)
    for line in lines:
        record = json.loads(line)
        assert "id" in record
        assert "text" in record
