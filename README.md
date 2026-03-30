# Linux RAG Assistant

A fully local, open-source RAG (Retrieval-Augmented Generation) pipeline that answers Linux command queries by retrieving relevant man page documentation from a vector store — instead of relying on the LLM's internal training data.

Exposed as an **MCP (Model Context Protocol) server** for structured, interoperable access from Claude Desktop, IDE plugins, or any MCP-compatible client.

## Architecture

```
User Query → MCP Server → Embed Query → ChromaDB Search → Retrieve Top-K Chunks
                                                              ↓
                                          Prompt Assembly (System + Context + Query)
                                                              ↓
                                                     Ollama LLM (mistral)
                                                              ↓
                                                    Grounded Answer (cited)
```

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| LLM Runtime | [Ollama](https://ollama.com/docs) | Local LLM inference |
| LLM Model | [Mistral](https://ollama.com/library/mistral) | Open-source language model |
| Vector DB | [ChromaDB](https://docs.trychroma.com) | Embedding storage & similarity search |
| Embeddings | [all-MiniLM-L6-v2](https://www.sbert.net/docs) | 384-dim sentence embeddings (CPU) |
| MCP Server | [MCP Python SDK](https://modelcontextprotocol.io/docs) | Structured tool interface |
| Data Source | [man7.org](https://man7.org/linux/man-pages/) | Official Linux man pages |

**All free tier. All local. No API keys required.**

---

## Prerequisites

- **Python 3.11+**
- **Ollama** installed and running

```bash
# Install Ollama: https://ollama.com/download
ollama serve          # Start Ollama (keep running in background)
ollama pull mistral   # Download the mistral model (~4.1 GB)
```

---

## Setup

### 1. Clone and install dependencies

```bash
cd linux-rag-assistant
python -m venv venv

# Activate virtual environment
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env if you want to change defaults (model, paths, etc.)
```

### 3. Build the vector store (one-time)

```bash
# Step 1: Fetch man pages from official sources
python scripts/scrape_manpages.py

# Step 2: Chunk into embedding-sized pieces
python scripts/preprocess.py

# Step 3: Embed into ChromaDB
python vectorstore/embed.py
```

This scrapes 27+ Linux command man pages, chunks them into ~624 pieces, and embeds them into a local ChromaDB vector store.

### 4. Verify

```bash
# Run the test suite
python -m pytest tests/ -v
```

---

## Usage

### As an MCP Server (Claude Desktop / IDE)

Add to your Claude Desktop config (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "linux-rag-assistant": {
      "command": "python",
      "args": ["mcp_server/server.py"],
      "cwd": "/absolute/path/to/linux-rag-assistant"
    }
  }
}
```

Or with the virtual environment python:

```json
{
  "mcpServers": {
    "linux-rag-assistant": {
      "command": "/absolute/path/to/linux-rag-assistant/venv/bin/python",
      "args": ["mcp_server/server.py"],
      "cwd": "/absolute/path/to/linux-rag-assistant"
    }
  }
}
```

On **Windows**, use `venv\\Scripts\\python.exe` instead.

### Start the server manually (for testing)

```bash
python mcp_server/server.py
```

The server communicates over **stdio** (JSON-RPC 2.0). It will print health check status to stderr.

---

## MCP Capabilities

### Tools

| Tool | Description | Uses LLM? |
|------|-------------|-----------|
| `search_command` | Semantic search across all man pages | No |
| `lookup_command` | Retrieve docs for a specific command by name | No |
| `suggest_command` | Suggest commands for a task with explanations | Yes (Ollama) |

### Resources

| URI | Description |
|-----|-------------|
| `command://list` | Lists all indexed commands with available sections |

### Prompts

| Name | Description |
|------|-------------|
| `linux-assistant` | Pre-built prompt template with retrieved man page context |

---

## Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `OLLAMA_MODEL` | `mistral` | Ollama model for generation |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama server address |
| `CHROMA_DB_PATH` | `./vectorstore/chroma_db` | ChromaDB storage path |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-Transformers model |
| `RETRIEVAL_TOP_K` | `5` | Default chunks to retrieve |
| `SIMILARITY_THRESHOLD` | `0.3` | Minimum cosine similarity score |

---

## Indexed Commands (27)

| Category | Commands |
|----------|----------|
| System Logs | `dmesg`, `journalctl` |
| Service Management | `systemctl` |
| Disk & Storage | `lsblk`, `fdisk`, `mount`, `df`, `du` |
| Network | `ip`, `ss`, `ping`, `curl`, `netstat` |
| Process Management | `ps`, `top`, `kill`, `nice` |
| File Operations | `find`, `grep`, `sed`, `chmod`, `chown`, `ls`, `cp`, `mv`, `rm` |
| Package Management | `dpkg` |

---

## Project Structure

```
linux-rag-assistant/
├── scripts/
│   ├── scrape_manpages.py       # Fetch man pages from man7.org
│   └── preprocess.py            # Chunk into embedding-sized pieces
├── vectorstore/
│   └── embed.py                 # Embed chunks into ChromaDB
├── rag/
│   ├── retriever.py             # Query ChromaDB for relevant chunks
│   ├── prompt_builder.py        # Build grounded prompts
│   └── llm_client.py            # Call Ollama REST API
├── mcp_server/
│   ├── server.py                # MCP server entry point (stdio)
│   ├── tools/
│   │   ├── search_command.py    # Semantic search tool
│   │   ├── lookup_command.py    # Direct command lookup tool
│   │   └── suggest_command.py   # Full RAG suggestion tool
│   └── resources/
│       └── command_list.py      # Resource: available commands
├── data/
│   ├── raw/                     # Scraped man page text files
│   └── processed/
│       └── chunks.jsonl         # Chunked documents
├── tests/                       # 29 tests
├── requirements.txt
├── .env.example
└── README.md
```

---

## Official References

| Component | Documentation |
|-----------|--------------|
| Ollama | https://ollama.com/docs |
| Ollama API | https://github.com/ollama/ollama/blob/main/docs/api.md |
| ChromaDB | https://docs.trychroma.com |
| Sentence-Transformers | https://www.sbert.net/docs |
| MCP Specification | https://modelcontextprotocol.io/specification/2025-03-26 |
| MCP Python SDK | https://modelcontextprotocol.io/docs |
| Linux man-pages | https://man7.org/linux/man-pages/ |
| systemd docs | https://www.freedesktop.org/software/systemd/man/latest/ |

---

**FOSS Club of CIT — All components open-source, all execution local.**
