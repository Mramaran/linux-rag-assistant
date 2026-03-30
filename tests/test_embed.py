"""Tests for the ChromaDB embedding pipeline."""
import json
import pytest


@pytest.fixture
def sample_chunks(tmp_path):
    """Create a minimal chunks.jsonl for testing."""
    chunks = [
        {
            "id": "echo_name_000",
            "command": "echo",
            "section": "NAME",
            "text": "echo - display a line of text",
            "source": "man7.org/linux/man-pages/man1/echo.1.html",
            "token_count": 7,
        },
        {
            "id": "echo_description_000",
            "command": "echo",
            "section": "DESCRIPTION",
            "text": "Echo the STRING(s) to standard output.",
            "source": "man7.org/linux/man-pages/man1/echo.1.html",
            "token_count": 6,
        },
    ]
    jsonl_path = tmp_path / "chunks.jsonl"
    with open(jsonl_path, "w") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk) + "\n")
    return str(jsonl_path)


def test_load_chunks_from_jsonl(sample_chunks):
    """Should load chunk records from JSONL file."""
    from vectorstore.embed import load_chunks

    chunks = load_chunks(sample_chunks)
    assert len(chunks) == 2
    assert chunks[0]["id"] == "echo_name_000"


def test_create_collection_and_upsert(sample_chunks, tmp_path):
    """Should create ChromaDB collection and upsert chunks."""
    from vectorstore.embed import load_chunks, create_and_populate_collection

    chunks = load_chunks(sample_chunks)
    db_path = str(tmp_path / "test_chroma_db")

    collection = create_and_populate_collection(chunks, db_path)

    assert collection.count() == 2
    assert collection.name == "linux_manpages"


def test_collection_is_queryable(sample_chunks, tmp_path):
    """Should be able to query the populated collection."""
    from vectorstore.embed import load_chunks, create_and_populate_collection

    chunks = load_chunks(sample_chunks)
    db_path = str(tmp_path / "test_chroma_db")

    collection = create_and_populate_collection(chunks, db_path)

    results = collection.query(
        query_texts=["display text output"],
        n_results=2,
    )

    assert len(results["ids"][0]) == 2
    assert results["metadatas"][0][0]["command"] == "echo"
