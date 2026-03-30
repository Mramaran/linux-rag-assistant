"""
Embed man page chunks into ChromaDB using Sentence-Transformers.

Embedding model: all-MiniLM-L6-v2 (384 dimensions, ~80MB, CPU-only, Apache 2.0)
Ref: https://www.sbert.net/docs/sentence_transformer/pretrained_models.html

ChromaDB persistent client:
Ref: https://docs.trychroma.com/docs/run-chroma/persistent-client

Batch size of 100 for upserts (ChromaDB recommendation).
"""
import json
import os
import sys

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# Defaults — override via .env
DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
DEFAULT_CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./vectorstore/chroma_db")
COLLECTION_NAME = "linux_manpages"
BATCH_SIZE = 100


def load_chunks(jsonl_path: str) -> list[dict]:
    """
    Load chunk records from a JSONL file.

    Args:
        jsonl_path: Path to chunks.jsonl.

    Returns:
        List of chunk record dicts.
    """
    chunks = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def create_and_populate_collection(
    chunks: list[dict],
    db_path: str = DEFAULT_CHROMA_DB_PATH,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> chromadb.Collection:
    """
    Create a ChromaDB collection and upsert all chunks.

    Uses SentenceTransformerEmbeddingFunction so ChromaDB handles
    embedding automatically on insert and query.

    Ref: https://docs.trychroma.com/docs/overview/getting-started

    Args:
        chunks: List of chunk record dicts.
        db_path: Path for ChromaDB persistent storage.
        model_name: Sentence-Transformers model name.

    Returns:
        The populated ChromaDB Collection.
    """
    embedding_fn = SentenceTransformerEmbeddingFunction(model_name=model_name)

    client = chromadb.PersistentClient(path=db_path)

    # Get or create the collection
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},  # cosine distance
    )

    # Upsert in batches of BATCH_SIZE
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i : i + BATCH_SIZE]

        collection.upsert(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[
                {
                    "command": c["command"],
                    "section": c["section"],
                    "source": c["source"],
                }
                for c in batch
            ],
        )
        print(f"  Upserted batch {i // BATCH_SIZE + 1} ({len(batch)} chunks)", file=sys.stderr)

    print(f"Collection '{COLLECTION_NAME}' now has {collection.count()} documents.", file=sys.stderr)
    return collection


if __name__ == "__main__":
    jsonl_path = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "chunks.jsonl")

    if not os.path.exists(jsonl_path):
        print(f"ERROR: {jsonl_path} not found. Run scripts/preprocess.py first.", file=sys.stderr)
        sys.exit(1)

    chunks = load_chunks(jsonl_path)
    print(f"Loaded {len(chunks)} chunks from {jsonl_path}", file=sys.stderr)

    create_and_populate_collection(chunks)
    print("Done. Vector store populated.", file=sys.stderr)
