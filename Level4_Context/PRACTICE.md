# Level 4 — Context: Theory & Practice

> Domain: Universal History AI System  
> Prerequisite: Level 3 Agents  
> New dependencies: `chromadb>=0.4.0`, `mcp>=1.0.0`

---

## How Level 4 builds on Level 3

| Level 3 built | Level 4 adds |
|---|---|
| Single ReAct agent | Orchestrator + specialized agent teams |
| In-memory semantic memory | ChromaDB persistent vector store |
| Sequential state machine | Parallel task DAGs with asyncio |
| Retry / fallback chains | Multi-provider orchestration |
| Single context window | Long-document strategies (map-reduce, compression) |
| Custom tool code per project | MCP server (define once, use anywhere) |

---

## 01 · Long Context Management

### Core concept
Every model has a hard context limit. Fitting large documents requires strategies that trade off coverage, cost, and information loss.

### Five strategies

**Truncation (baseline):**
```python
text[:max_words]  # Simple, but loses everything after the cut
```

**Map-reduce:**
```
Chunk 1 → Summary 1 ─┐
Chunk 2 → Summary 2 ─┤─► Reduce → Final answer
Chunk 3 → Summary 3 ─┘
```
*Full coverage, but per-chunk summaries lose cross-chunk relationships.*

**Hierarchical:**
Apply map-reduce recursively until one chunk remains. More LLM calls, but handles very long documents.

**Context compression:**
Ask the LLM to compress the text, guided by the question:
```python
prompt = f"Compress to ~300 words. Prioritize info about: {question}.\n\n{text}"
```
*Intelligent: preserves semantically relevant content. 1-2 calls.*

**Sliding window:**
```
[Window 1 (w1-w200)] → Summary₁
[Window 2 (w150-w350)] → "Given prev: Summary₁, update with: Window 2" → Summary₂
```
*Full coverage, carries context across windows, preserves narrative continuity.*

### Strategy selection guide
| Document | Question type | Recommended |
|---|---|---|
| Short (< context) | Any | No strategy needed |
| Long, broad question | Any | Map-reduce |
| Long, focused question | Specific fact | Compression |
| Long narrative | Sequential understanding | Sliding window |
| Very long (> 10K words) | Any | Hierarchical |

### Checkpoint questions
- Why does map-reduce lose cross-chunk information?
- What is the "lost in the middle" problem?
- For a 10,000-word document with a focused question, which strategy minimizes LLM calls while maximizing relevance?

---

## 02 · Multi-Agent Orchestration

### Core concept
Specialized agents produce better results for specific tasks. An orchestrator coordinates a team — decomposing problems, routing sub-tasks, and aggregating outputs.

### Sequential pipeline
```
Orchestrator → Searcher → Analyst → Writer → Critic → Revisor
```
Each agent's output becomes the next agent's input. Total time = sum of all calls.

### Parallel fan-out
```
Orchestrator → [Economic lens │ Military lens │ Cultural lens │ Political lens]
                              ↓ (parallel)
                         Synthesizer
```
Total time ≈ slowest single agent. Ideal for independent perspectives.

### When to use multi-agent
| Use single agent | Use multi-agent |
|---|---|
| Simple factual question | Complex research requiring synthesis |
| Latency is critical | Quality is critical |
| Task is well-understood | Task benefits from self-critique |
| Budget is tight | You need an audit trail |

### Communication overhead
Every agent transition = one extra LLM call. A 6-agent pipeline costs 6× more than a single call. The quality gain must justify this overhead.

### Checkpoint questions
- When does agent specialization help vs. a single capable agent?
- How do you prevent agents from contradicting each other in a pipeline?
- In the fan-out pattern, how do you aggregate conflicting perspectives?

---

## 03 · Persistent Vector Store (ChromaDB)

### Core concept
Level 3 semantic memory lived in RAM. ChromaDB persists embeddings to disk — enabling cross-session associative recall at scale.

### ChromaDB concepts
```python
import chromadb
client = chromadb.PersistentClient(path="./data/chroma_db")
col    = client.get_or_create_collection("history", metadata={"hnsw:space": "cosine"})

# Add documents
col.add(documents=[text], embeddings=[vec], metadatas=[meta], ids=[id])

# Query
results = col.query(query_embeddings=[q_vec], n_results=3)
```

### Three retrieval modes

**Dense (vector only):**
```python
col.query(query_embeddings=[q_vec], n_results=3)
```

**Metadata-filtered:**
```python
col.query(query_embeddings=[q_vec], n_results=3, where={"tags": {"$contains": "warfare"}})
```

**Hybrid (vector + keyword):**
```python
# Manual: weight-combine dense score and keyword match indicator
score = alpha * vector_score + (1 - alpha) * keyword_match
```

### HNSW index
ChromaDB uses Hierarchical Navigable Small Worlds — an approximate nearest-neighbor algorithm that scales to millions of vectors with sub-millisecond query time. The trade-off: approximate (not exact) nearest neighbors, configurable precision.

### vs SQLite (Level 3)
| | SQLite | ChromaDB |
|---|---|---|
| Storage | Text, numbers | Text + embedding vectors |
| Search | Keyword (LIKE) | Semantic + optional keyword |
| Index | B-tree | HNSW |
| Persistence | ✅ | ✅ |

### Checkpoint questions
- What is HNSW and how does it scale better than brute-force nearest-neighbor search?
- When does keyword search outperform vector search?
- What is the disk cost of storing 768-dim float32 vectors at scale?

---

## 04 · Parallel Workflows

### Core concept
Independent tasks can run concurrently using `asyncio`. This reduces total latency from `Σ(task_times)` to `max(task_times)`.

### asyncio fundamentals
```python
async def task():
    result = await some_io_operation()  # suspends, lets other tasks run
    return result

# Run 4 tasks concurrently:
results = await asyncio.gather(task1(), task2(), task3(), task4())
```

### Four patterns

**Fan-out / Fan-in:**
```python
tasks   = [async_generate(prompt) for prompt in prompts]
results = await asyncio.gather(*tasks)
```

**Scatter-gather (with failure isolation):**
```python
async def safe(task):
    try:
        return await asyncio.wait_for(task, timeout=10.0)
    except (TimeoutError, Exception) as e:
        return error_placeholder(e)
```

**Async map-reduce:**
```python
summaries = await asyncio.gather(*[summarize(chunk) for chunk in chunks])  # map (parallel)
final     = await reduce(summaries)                                          # reduce (sequential)
```

**Task DAG:**
```python
# Express dependencies; runner parallelizes independent tasks automatically
dag = TaskDAG([
    Task("A", ..., deps=[]),
    Task("B", ..., deps=[]),
    Task("C", ..., deps=["A", "B"]),  # waits for A and B
])
```

### When parallelism hurts
- **Rate limits:** 4 concurrent calls may hit API rate limits faster
- **Shared state:** concurrent writes to the same resource need locks
- **Overhead:** asyncio event loop has overhead; for 2 tasks, sequential may be faster

### Checkpoint questions
- What is the difference between concurrency and parallelism in Python?
- Why does speedup < N even when running N tasks in parallel?
- How do you handle a DAG task that fails — do downstream tasks still run?

---

## 05 · Model Context Protocol (MCP)

### Core concept
MCP is Anthropic's open standard for connecting LLMs to tools. Define tools once as an MCP server; any MCP client (Claude Desktop, Claude Code, IDE extensions) can discover and call them.

### Architecture
```
History MCP Server (this module)
        ↑ stdio transport
Claude Desktop ←→ search_history, ask_historian, ...
        ↑
Claude Code
```

### FastMCP pattern
```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("History Research")

@mcp.tool()
def search_history(query: str, top_k: int = 3) -> str:
    """Search the history knowledge base.
    Args:
        query: The search query
        top_k: Number of results
    """
    return impl_search(query, top_k)

mcp.run(transport="stdio")
```

FastMCP generates JSON schema automatically from Python type hints and docstrings.

### MCP vs Anthropic function calling

| | Function calling (Level 2) | MCP |
|---|---|---|
| Definition | Inline JSON schema | Python decorator |
| Scope | Per-request | Cross-session, cross-client |
| Discovery | Hardcoded | Dynamic |
| Reuse | Copy-paste | Server config |
| Transport | HTTP (direct API) | stdio / HTTP |

### Claude Desktop config
```json
{
  "mcpServers": {
    "history": {
      "command": "python",
      "args": ["/path/to/mcp_server.py", "--serve"]
    }
  }
}
```

### Checkpoint questions
- What is the difference between an MCP tool and an MCP resource?
- Why does MCP use stdio transport for local tools?
- What are the security implications of an MCP server? Who can call it?

---

## Concept connections

```
Long Context (4.01) ──────────────────────► Feeds into Multi-Agent:
                                             the Analyst agent uses map-reduce
                                             when retrieved docs are too long

Multi-Agent (4.02) ───────────────────────► Uses Parallel Workflows (4.04):
                                             fan-out runs lens agents simultaneously,
                                             fan-in collects perspectives

Vector Store (4.03) ──────────────────────► Replaces Level 3 in-memory SemanticMemory:
                                             used by the Searcher agent in 4.02
                                             and by the MCP ask_historian tool

Parallel Workflows (4.04) ────────────────► Powers Multi-Agent fan-out (4.02)
                                             and Async map-reduce (4.01)

MCP Server (4.05) ────────────────────────► Exposes all tools from 4.01–4.04
                                             as a discoverable server for any client
```

---

## End-to-end Level 4 challenge

Build a **Parallel History Research System** that combines all five concepts:

1. **Long Context (4.01):** Take the full KB as a long document. Use context compression to create a focused summary for each research question
2. **Multi-Agent (4.02):** Deploy a 4-agent team (orchestrator, searcher, analyst, writer) where the searcher uses ChromaDB
3. **Vector Store (4.03):** Pre-populate ChromaDB with all KB entries + any facts the agent learns during the session
4. **Parallel Workflows (4.04):** Fan-out the orchestrator's sub-queries in parallel; fan-in the results before synthesis
5. **MCP Server (4.05):** Expose the final system as an MCP server so Claude Desktop can use it interactively

**Test question:** "Compare the economic and military factors that led to the collapse of Rome, the Han Dynasty, and the Byzantine Empire — and identify whether any patterns recur."

Expected output: a structured comparative report produced in under 30s, with all sources cited, all agent outputs logged, and the server running for follow-up questions.
