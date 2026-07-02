"""
MODULE 4.05 — Model Context Protocol (MCP) Server
Concept: MCP lets you expose your agent's tools as a server that any MCP-compatible
         client (Claude Desktop, Claude Code, IDEs) can discover and call.

Architecture:
  This module = MCP server
  Claude Desktop / Claude Code = MCP client

MCP concepts:
  - Tool:     a function the client can call (with name, description, schema)
  - Resource: data the client can read (like a file or API endpoint)
  - Prompt:   pre-built prompt templates exposed to the client
  - Transport: stdio (for Claude Desktop) or HTTP/SSE (for remote)

Setup to use with Claude Desktop:
  1. pip install mcp
  2. python mcp_server.py   (runs the server over stdio)
  3. Add to Claude Desktop config:
     {
       "mcpServers": {
         "history": {
           "command": "python",
           "args": ["/path/to/mcp_server.py"]
         }
       }
     }

Key questions:
  - What is the difference between MCP tools and Anthropic function calling?
  - Why does MCP use stdio transport for local tools?
  - How do you make an MCP tool schema self-documenting?
"""

import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import numpy as np
from backend.hybrid_client import client

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")

def load_data(filename):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)

KB = load_data("knowledge_base.json")


# ── Tool implementations (history domain) ─────────────────────────────────────

def _cosine(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def _search_kb(query: str, top_k: int = 3) -> list[dict]:
    q_vec  = client.embed(query).vector
    scored = sorted(
        [(_cosine(q_vec, client.embed(f"{e['title']}: {e['text']}").vector), e) for e in KB],
        reverse=True,
    )
    return [e for _, e in scored[:top_k]]

def impl_search_history(query: str, top_k: int = 3) -> str:
    results = _search_kb(query, top_k=top_k)
    return "\n\n".join(f"[{e['id']}] {e['title']}\n{e['text']}" for e in results)

def impl_get_empire_timeline(empire_name: str) -> str:
    matches = [e for e in KB if empire_name.lower() in e["title"].lower()]
    return matches[0]["text"] if matches else f"No timeline data for '{empire_name}'"

def impl_calculate_time_span(start_date: str, end_date: str) -> str:
    def parse(d: str) -> int:
        d = d.strip()
        return -int(d.replace("BCE", "").strip()) if "BCE" in d else int(d.replace("CE", "").strip())
    try:
        span = abs(parse(end_date) - parse(start_date))
        return f"{span} years between {start_date} and {end_date}."
    except Exception as e:
        return f"Parse error: {e}"

def impl_compare_civilizations(civilization_a: str, civilization_b: str) -> str:
    return client.generate(
        f"Compare '{civilization_a}' and '{civilization_b}' across governance, "
        f"economy, and military strength. One sentence per dimension.",
        max_tokens=200,
    ).text

def impl_list_topics() -> str:
    topics = list({tag for e in KB for tag in e.get("tags", [])})
    return f"Available topics: {', '.join(sorted(topics))}"

def impl_ask_historian(question: str) -> str:
    context = impl_search_history(question, top_k=2)
    return client.generate(
        f"Answer this question using your knowledge and the context below.\n"
        f"Question: {question}\n\nContext:\n{context}",
        system="You are a knowledgeable historian specializing in world history.",
        max_tokens=400,
    ).text


# ── MCP Server (FastMCP) ───────────────────────────────────────────────────────

def build_mcp_server():
    """Build and return the FastMCP server instance."""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:
        raise ImportError("mcp not installed. Run: pip install mcp")

    mcp = FastMCP(
        name="Universal History Research",
        instructions=(
            "A history research assistant with access to a curated knowledge base "
            "on ancient and medieval civilizations, empires, and historical events."
        ),
    )

    @mcp.tool()
    def search_history(query: str, top_k: int = 3) -> str:
        """Search the Universal History knowledge base using semantic similarity.

        Args:
            query: The search query (e.g., "causes of Roman Empire decline")
            top_k: Number of results to return (1-5)
        """
        return impl_search_history(query, top_k=min(max(top_k, 1), 5))

    @mcp.tool()
    def get_empire_timeline(empire_name: str) -> str:
        """Get detailed timeline and history for a specific empire or civilization.

        Args:
            empire_name: Name of the empire (e.g., "Roman Empire", "Han Dynasty")
        """
        return impl_get_empire_timeline(empire_name)

    @mcp.tool()
    def calculate_time_span(start_date: str, end_date: str) -> str:
        """Calculate the number of years between two historical dates.

        Args:
            start_date: Start date (e.g., "27 BCE", "476 CE")
            end_date:   End date   (e.g., "476 CE", "1453 CE")
        """
        return impl_calculate_time_span(start_date, end_date)

    @mcp.tool()
    def compare_civilizations(civilization_a: str, civilization_b: str) -> str:
        """Compare two civilizations across governance, economy, and military.

        Args:
            civilization_a: First civilization (e.g., "Roman Empire")
            civilization_b: Second civilization (e.g., "Han Dynasty")
        """
        return impl_compare_civilizations(civilization_a, civilization_b)

    @mcp.tool()
    def ask_historian(question: str) -> str:
        """Ask a comprehensive historical question. Retrieves relevant sources and answers.

        Args:
            question: Any historical question (e.g., "What caused the Black Death?")
        """
        return impl_ask_historian(question)

    @mcp.tool()
    def list_topics() -> str:
        """List all available topics in the knowledge base."""
        return impl_list_topics()

    # Resource: expose the full KB as a readable resource
    @mcp.resource("history://knowledge-base")
    def knowledge_base_resource() -> str:
        """The full Universal History knowledge base."""
        return json.dumps([{"id": e["id"], "title": e["title"], "tags": e.get("tags", [])} for e in KB], indent=2)

    # Prompt template
    @mcp.prompt()
    def research_question(topic: str, depth: str = "overview") -> str:
        """Generate a research prompt for a historical topic.

        Args:
            topic: Historical topic to research
            depth: "overview", "detailed", or "comparative"
        """
        templates = {
            "overview":    f"Give a concise overview of {topic}: key dates, main figures, and historical significance.",
            "detailed":    f"Provide a detailed analysis of {topic}: causes, timeline, key events, consequences, and historiographical debates.",
            "comparative": f"Compare {topic} with a parallel event or civilization from a different region or era.",
        }
        return templates.get(depth, templates["overview"])

    return mcp


# ── Standalone test (without running as MCP server) ────────────────────────────

def test_tools():
    """Test all tool implementations locally without MCP transport."""
    print(f"Provider: {client.status()['active_provider']}\n")

    print("=== TOOL TESTS ===\n")

    print("1. search_history('causes of empire collapse')")
    r = impl_search_history("causes of empire collapse", top_k=2)
    print(r[:200] + "...\n")

    print("2. get_empire_timeline('Roman Empire')")
    r = impl_get_empire_timeline("Roman Empire")
    print(r[:200] + "...\n")

    print("3. calculate_time_span('27 BCE', '476 CE')")
    r = impl_calculate_time_span("27 BCE", "476 CE")
    print(r + "\n")

    print("4. compare_civilizations('Roman Empire', 'Han Dynasty')")
    r = impl_compare_civilizations("Roman Empire", "Han Dynasty")
    print(r[:200] + "...\n")

    print("5. list_topics()")
    r = impl_list_topics()
    print(r + "\n")

    print("6. ask_historian('What ended the Silk Road?')")
    r = impl_ask_historian("What ended the Silk Road?")
    print(r[:200] + "...")


def main():
    import sys
    if "--serve" in sys.argv:
        # Run as MCP server (stdio transport for Claude Desktop)
        print("Starting MCP server over stdio...", file=sys.stderr)
        mcp = build_mcp_server()
        mcp.run(transport="stdio")
    else:
        # Test tools locally
        test_tools()


if __name__ == "__main__":
    main()
