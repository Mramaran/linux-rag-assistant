"""Tests for the RAG retriever."""
import json
import pytest

from vectorstore.embed import load_chunks, create_and_populate_collection


@pytest.fixture
def populated_collection(tmp_path):
    """Create a ChromaDB collection with test data."""
    chunks = [
        {"id": "df_desc_000", "command": "df", "section": "DESCRIPTION",
         "text": "df displays the amount of disk space available on the file system containing each file name argument.",
         "source": "man7.org/linux/man-pages/man1/df.1.html", "token_count": 18},
        {"id": "du_desc_000", "command": "du", "section": "DESCRIPTION",
         "text": "du estimates file space usage. Summarize disk usage of the set of FILEs, recursively for directories.",
         "source": "man7.org/linux/man-pages/man1/du.1.html", "token_count": 17},
        {"id": "ls_desc_000", "command": "ls", "section": "DESCRIPTION",
         "text": "ls lists directory contents. List information about the FILEs.",
         "source": "man7.org/linux/man-pages/man1/ls.1.html", "token_count": 11},
        {"id": "systemctl_examples_000", "command": "systemctl", "section": "EXAMPLES",
         "text": "systemctl --failed lists all units that failed to start during boot or runtime.",
         "source": "man7.org/linux/man-pages/man1/systemctl.1.html", "token_count": 14},
    ]

    jsonl_path = tmp_path / "chunks.jsonl"
    with open(jsonl_path, "w") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk) + "\n")

    loaded = load_chunks(str(jsonl_path))
    db_path = str(tmp_path / "chroma_db")
    collection = create_and_populate_collection(loaded, db_path)
    return collection


def test_retrieve_returns_results(populated_collection):
    """Should return relevant chunks for a disk space query."""
    from rag.retriever import retrieve

    results = retrieve("check disk space", populated_collection, top_k=3)

    assert len(results) > 0
    assert len(results) <= 3
    commands = [r["command"] for r in results]
    assert "df" in commands or "du" in commands


def test_retrieve_result_structure(populated_collection):
    """Each result should have command, section, text, score."""
    from rag.retriever import retrieve

    results = retrieve("list directory", populated_collection, top_k=2)

    for result in results:
        assert "command" in result
        assert "section" in result
        assert "text" in result
        assert "score" in result
        assert isinstance(result["score"], float)


def test_retrieve_respects_threshold(populated_collection):
    """Results below the similarity threshold should be filtered out."""
    from rag.retriever import retrieve

    # A very unrelated query should return fewer results with high threshold
    results = retrieve("quantum computing algorithms", populated_collection, top_k=4, threshold=0.5)

    # With a high threshold, irrelevant results are filtered
    assert len(results) < 4


def test_retrieve_by_command_metadata(populated_collection):
    """Should be able to filter by command name using metadata."""
    from rag.retriever import retrieve_by_command

    results = retrieve_by_command("systemctl", populated_collection)

    assert len(results) > 0
    for r in results:
        assert r["command"] == "systemctl"
