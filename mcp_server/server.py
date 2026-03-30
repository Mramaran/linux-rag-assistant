"""
MCP Server entry point — stdio transport.

Exposes the Linux RAG Assistant as an MCP server with:
- 3 Tools: search_command, lookup_command, suggest_command
- 1 Resource: command://list
- 1 Prompt: linux-assistant

Transport: stdio (JSON-RPC 2.0 over stdin/stdout)
Ref: https://modelcontextprotocol.io/specification/2025-03-26/basic/transports#stdio

MCP Python SDK:
Ref: https://modelcontextprotocol.io/docs
"""
import json
import os
import sys

# Ensure the project root is on sys.path so absolute imports resolve
# regardless of how the script is invoked.
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _PROJECT_ROOT)

# Set working directory to project root so relative paths in .env resolve correctly
# (Claude Desktop launches MCP servers from its own install directory)
os.chdir(_PROJECT_ROOT)

from dotenv import load_dotenv
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import (
    TextContent,
    Tool,
    Resource,
    Prompt,
    PromptArgument,
    PromptMessage,
    GetPromptResult,
)

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from mcp_server.tools.search_command import handle_search_command
from mcp_server.tools.lookup_command import handle_lookup_command
from mcp_server.tools.suggest_command import handle_suggest_command
from mcp_server.resources.command_list import handle_command_list
from rag.llm_client import check_ollama_health
from rag.prompt_builder import build_prompt

load_dotenv()

# Configuration from environment
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./vectorstore/chroma_db")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
COLLECTION_NAME = "linux_manpages"

# Initialize MCP Server
app = Server("linux-rag-assistant")

# Global collection reference (set during initialization)
_collection = None


def _get_collection():
    """Lazy-load the ChromaDB collection."""
    global _collection
    if _collection is None:
        embedding_fn = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
        client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        _collection = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_fn,
        )
        print(f"[init] Loaded collection '{COLLECTION_NAME}' with {_collection.count()} documents", file=sys.stderr)
    return _collection


# ──────────────────────────────────────────────
# TOOLS
# Ref: https://modelcontextprotocol.io/specification/2025-03-26/server/tools
# ──────────────────────────────────────────────

@app.list_tools()
async def list_tools():
    return [
        Tool(
            name="search_command",
            description="Semantic search across all indexed Linux man pages. Returns the most relevant chunks for a natural language query.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language question about Linux commands (e.g., 'check disk space')",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of results to return (1-20, default 5)",
                        "default": 5,
                        "minimum": 1,
                        "maximum": 20,
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="lookup_command",
            description="Retrieve documentation for a specific Linux command by exact name. Optionally filter to a specific man page section.",
            inputSchema={
                "type": "object",
                "properties": {
                    "command_name": {
                        "type": "string",
                        "description": "Exact Linux command name (e.g., 'systemctl', 'grep')",
                    },
                    "section": {
                        "type": "string",
                        "description": "Optional section: NAME, SYNOPSIS, DESCRIPTION, OPTIONS, EXAMPLES, or SEE ALSO",
                        "enum": ["NAME", "SYNOPSIS", "DESCRIPTION", "OPTIONS", "EXAMPLES", "SEE ALSO"],
                    },
                },
                "required": ["command_name"],
            },
        ),
        Tool(
            name="suggest_command",
            description="Suggest Linux commands for a given task. Uses full RAG: retrieves relevant man page context and generates grounded suggestions via LLM.",
            inputSchema={
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "What you want to accomplish (e.g., 'free up disk space', 'monitor network traffic')",
                    },
                },
                "required": ["task"],
            },
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict):
    collection = _get_collection()

    if name == "search_command":
        results = handle_search_command(
            query=arguments["query"],
            top_k=arguments.get("top_k", 5),
            collection=collection,
        )
        return [TextContent(type="text", text=json.dumps(results, indent=2))]

    elif name == "lookup_command":
        results = handle_lookup_command(
            command_name=arguments["command_name"],
            section=arguments.get("section"),
            collection=collection,
        )
        if not results:
            return [TextContent(
                type="text",
                text=f"Command '{arguments['command_name']}' is not in the indexed dataset. "
                     "Use the command://list resource to see available commands.",
            )]
        return [TextContent(type="text", text=json.dumps(results, indent=2))]

    elif name == "suggest_command":
        if not check_ollama_health():
            return [TextContent(
                type="text",
                text="LLM service unavailable. Ensure Ollama is running with 'ollama serve', "
                     "then verify with 'curl http://localhost:11434/api/tags'",
            )]
        result = handle_suggest_command(
            task=arguments["task"],
            collection=collection,
        )
        return [TextContent(type="text", text=json.dumps(result, indent=2))]

    else:
        return [TextContent(type="text", text=f"Unknown tool: {name}")]


# ──────────────────────────────────────────────
# RESOURCES
# Ref: https://modelcontextprotocol.io/specification/2025-03-26/server/resources
# ──────────────────────────────────────────────

@app.list_resources()
async def list_resources():
    return [
        Resource(
            uri="command://list",
            name="Available Linux Commands",
            description="Lists all Linux commands indexed in the vector store with available sections.",
            mimeType="application/json",
        ),
    ]


@app.read_resource()
async def read_resource(uri):
    if str(uri) == "command://list":
        collection = _get_collection()
        result = handle_command_list(collection)
        return json.dumps(result, indent=2)
    raise ValueError(f"Unknown resource: {uri}")


# ──────────────────────────────────────────────
# PROMPTS
# Ref: https://modelcontextprotocol.io/specification/2025-03-26/server/prompts
# ──────────────────────────────────────────────

@app.list_prompts()
async def list_prompts():
    return [
        Prompt(
            name="linux-assistant",
            description="System prompt for grounded Linux command assistance using man page retrieval.",
            arguments=[
                PromptArgument(
                    name="query",
                    description="Your Linux command question",
                    required=True,
                ),
            ],
        ),
    ]


@app.get_prompt()
async def get_prompt(name: str, arguments: dict | None = None):
    if name != "linux-assistant":
        raise ValueError(f"Unknown prompt: {name}")

    query = (arguments or {}).get("query", "")
    collection = _get_collection()

    # Retrieve context
    from rag.retriever import retrieve
    chunks = retrieve(query, collection, top_k=5)
    prompt = build_prompt(query, chunks)

    return GetPromptResult(
        description="Grounded Linux command assistant prompt with retrieved man page context.",
        messages=[
            PromptMessage(role="system", content=TextContent(type="text", text=prompt["system"])),
            PromptMessage(
                role="user",
                content=TextContent(
                    type="text",
                    text=f"CONTEXT:\n{prompt['context']}\n\nQUESTION:\n{prompt['query']}" if prompt["context"]
                    else f"QUESTION:\n{prompt['query']}",
                ),
            ),
        ],
    )


# ──────────────────────────────────────────────
# MAIN — stdio transport
# ──────────────────────────────────────────────

async def main():
    """Run the MCP server over stdio."""
    # Health checks at startup
    print("[init] Starting linux-rag-assistant MCP server...", file=sys.stderr)

    try:
        collection = _get_collection()
        count = collection.count()
        if count == 0:
            print("[WARN] Vector store is empty. Run 'python vectorstore/embed.py' first.", file=sys.stderr)
        else:
            print(f"[init] Vector store OK: {count} chunks indexed", file=sys.stderr)
    except Exception as e:
        print(f"[ERROR] Failed to load vector store: {e}", file=sys.stderr)
        print("[ERROR] Run the embedding pipeline first: python vectorstore/embed.py", file=sys.stderr)
        sys.exit(1)

    if check_ollama_health():
        print("[init] Ollama health check: OK", file=sys.stderr)
    else:
        print("[WARN] Ollama is not reachable. suggest_command tool will fail.", file=sys.stderr)

    print("[init] Server ready. Listening on stdio...", file=sys.stderr)

    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
