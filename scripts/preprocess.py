"""
Preprocess man pages: split by section, chunk, and write to JSONL.

Chunking strategy:
- Split by section headers (NAME, SYNOPSIS, DESCRIPTION, OPTIONS, EXAMPLES, SEE ALSO)
- Each section further split into chunks of ~300-500 tokens
- 50-token overlap between consecutive chunks

Ref: SBERT max input ~512 tokens — https://www.sbert.net/docs/sentence_transformer/pretrained_models.html
"""
import json
import os
import re
import sys


def split_sections(text: str) -> dict[str, str]:
    """
    Split man page text into named sections.

    Man page sections are identified by ALL-CAPS headers at the start of a line
    (e.g., NAME, SYNOPSIS, DESCRIPTION, OPTIONS, EXAMPLES, SEE ALSO).

    Args:
        text: Raw man page text.

    Returns:
        Dict mapping section name to section content.
    """
    # Match section headers: ALL-CAPS words, optionally followed by
    # whitespace and "top" (man7.org anchor), or trailing whitespace
    section_pattern = re.compile(r"^([A-Z][A-Z /&-]+?)(?:\s+top)?\s*$", re.MULTILINE)

    sections = {}
    matches = list(section_pattern.finditer(text))

    for i, match in enumerate(matches):
        section_name = match.group(1).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip()
        if content:
            sections[section_name] = content

    return sections


def chunk_text(text: str, max_tokens: int = 400, overlap_tokens: int = 50) -> list[str]:
    """
    Split text into overlapping chunks of approximately max_tokens words.

    Uses word count as a proxy for token count (close enough for MiniLM).

    Args:
        text: The text to chunk.
        max_tokens: Maximum words per chunk (default 400, within MiniLM's 512 limit).
        overlap_tokens: Words to overlap between consecutive chunks (default 50).

    Returns:
        List of text chunks.
    """
    words = text.split()

    if len(words) <= max_tokens:
        return [text.strip()] if text.strip() else []

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_tokens, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        # Advance by (max_tokens - overlap) to create overlap
        start += max_tokens - overlap_tokens

    return chunks


def process_manpage(command: str, text: str, max_tokens: int = 400, overlap_tokens: int = 50) -> list[dict]:
    """
    Process a single man page into chunk records.

    Each chunk record contains:
    - id: unique identifier (e.g., "systemctl_description_002")
    - command: the Linux command name
    - section: which man page section (e.g., DESCRIPTION)
    - text: the chunk content
    - source: attribution string
    - token_count: approximate word/token count

    Args:
        command: The Linux command name.
        text: Raw man page text.
        max_tokens: Maximum words per chunk.
        overlap_tokens: Words to overlap between chunks.

    Returns:
        List of chunk record dicts.
    """
    sections = split_sections(text)
    records = []

    for section_name, section_text in sections.items():
        chunks = chunk_text(section_text, max_tokens, overlap_tokens)

        for i, chunk in enumerate(chunks):
            section_slug = section_name.lower().replace(" ", "_")
            record = {
                "id": f"{command}_{section_slug}_{i:03d}",
                "command": command,
                "section": section_name,
                "text": chunk,
                "source": f"man7.org/linux/man-pages/man1/{command}.1.html",
                "token_count": len(chunk.split()),
            }
            records.append(record)

    return records


def write_chunks_jsonl(chunks: list[dict], output_path: str) -> None:
    """
    Write chunk records to a JSONL file (one JSON object per line).

    Args:
        chunks: List of chunk record dicts.
        output_path: Path to the output .jsonl file.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    raw_dir = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
    output_path = os.path.join(os.path.dirname(__file__), "..", "data", "processed", "chunks.jsonl")

    all_chunks = []
    for filename in sorted(os.listdir(raw_dir)):
        if not filename.endswith(".txt"):
            continue
        command = filename.replace(".txt", "")
        filepath = os.path.join(raw_dir, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()
        chunks = process_manpage(command, text)
        all_chunks.extend(chunks)
        print(f"[OK] {command}: {len(chunks)} chunks", file=sys.stderr)

    write_chunks_jsonl(all_chunks, output_path)
    print(f"\nTotal: {len(all_chunks)} chunks -> {output_path}", file=sys.stderr)
