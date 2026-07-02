# Level 5 — AI Systems: Theory & Practice

> Domain: Universal History AI System  
> Prerequisite: Level 4 Context  
> New dependency: none (all implementations are from scratch)

---

## How Level 5 builds on Level 4

| Level 4 built | Level 5 adds |
|---|---|
| ChromaDB dense retrieval | BM25 + dense + RRF hybrid search |
| Single-stage retrieval | Two-stage coarse → reranked |
| Manual quality assessment | Systematic evaluation (P@k, MRR, NDCG, LLM-as-judge) |
| Unmonitored LLM calls | Structured tracing, cost accounting, alert rules |
| Individual components | Integrated production system with failure handling |

---

## 01 · Hybrid Search

### Core concept
Neither keyword nor vector search is universally superior. BM25 wins on exact names and dates; dense vectors win on paraphrased conceptual queries. RRF merges both without requiring score calibration.

### BM25 formula
```
score(q, d) = Σ IDF(t) × tf(t,d) × (k1+1) / (tf(t,d) + k1×(1-b + b×dl/avgdl))
              t∈q

k1 = 1.5   (TF saturation: diminishing returns for repeated terms)
b  = 0.75  (length normalization: penalize longer documents moderately)
```

### Reciprocal Rank Fusion
```python
RRF(d) = Σ 1 / (k + rank(d, list_i))   # k=60 is standard
```
**Why k=60?** Caps max contribution at 1/61 ≈ 0.016. Prevents a rank-1 document from dominating the merged list. Empirically robust across many retrieval tasks.

### When each strategy wins

| Query type | BM25 | Dense | Hybrid |
|---|---|---|---|
| Exact entity ("476 CE") | ✅ Best | ❌ May miss | ✅ Good |
| Paraphrase ("empire fell") | ❌ Misses synonyms | ✅ Best | ✅ Good |
| Conceptual ("causes of decline") | ❌ Keyword miss | ✅ Best | ✅ Good |
| Mixed (typical user query) | ❌ Miss paraphrases | ❌ Miss exact | ✅ Best |

### Retrieval metrics
| Metric | Measures | Best for |
|---|---|---|
| Precision@k | Relevance of what's returned | When false positives are costly |
| Recall@k | Coverage of relevant docs | When missing docs is costly |
| MRR | Quality of first hit | Single-answer queries |
| NDCG | Position-weighted coverage | Ranked retrieval |

### Checkpoint questions
- Why does BM25 outperform dense search on exact entity names?
- What is RRF and why is it robust across different scoring scales?
- Why is NDCG better than P@k for ranked retrieval?

---

## 02 · Reranking

### Core concept
Two-stage retrieval separates recall (Stage 1, fast) from precision (Stage 2, slow). The reranker only processes a small candidate set — making expensive models practical.

### The pipeline
```
Full corpus (1M docs)
      ↓ Stage 1: Fast BM25 / dense
Candidates (top-200)
      ↓ Stage 2: LLM reranker
Final results (top-5)
```

### Three strategies

**Pointwise** (independent scoring):
```python
# One call per document — parallelizable
score = llm(f"Rate 1-10: relevance of this document\nQ: {q}\nDoc: {d}")
```

**Listwise** (comparative ranking):
```python
# One call for all documents — holistic comparison
order = llm(f"Rank these {n} documents by relevance. Return comma-separated numbers.")
```

**Fit-score** (binary):
```python
# Cheapest — shortest prompts
label = llm(f"Does this document help answer the query? Yes/Partial/No.")
```

### When reranking hurts
- Stage 1 candidate set is low quality → reranker can't fix what isn't there
- Very small corpus (< 20 docs) → Stage 1 already sees everything
- Latency budget is tight → N reranker calls dominate response time

### Checkpoint questions
- Why is two-stage retrieval more efficient than running a reranker over the full corpus?
- When does reranking *hurt* performance?
- What is the trade-off between pointwise and listwise reranking?

---

## 03 · Evaluation

### Core concept
Systematic evaluation is what separates engineering from guessing. Without it, you can't detect regressions, identify bottlenecks, or measure the impact of changes.

### Retrieval metrics (reference-based)
Require a labeled test set with known relevant document IDs.

```python
precision_at_k = hits / k
recall_at_k    = hits / total_relevant
mrr            = 1 / rank_of_first_hit
ndcg           = dcg / ideal_dcg       # position-weighted
```

### Generation metrics (LLM-as-judge, reference-free)
No ground-truth answers needed — use a second LLM call:

| Dimension | What it catches |
|---|---|
| Faithfulness | Hallucination — claims not in sources |
| Relevance | Off-topic — answered the wrong question |
| Coverage | Incompleteness — missed key aspects |

### Diagnosing bottlenecks
```
High faithfulness + Low relevance  → Fix question understanding
Low faithfulness + High relevance  → Fix grounding / citation
Low retrieval + OK generation      → Fix retrieval first (generator compensates with hallucination)
OK retrieval + Low generation      → Fix prompt / model
```

**The key rule:** Always fix retrieval before generation — the generator can't compensate for missing sources without hallucinating.

### Checkpoint questions
- What is the difference between faithfulness and accuracy?
- How do you evaluate without labeled ground-truth answers?
- If P@3=0.33 and faithfulness=0.9, which layer should you fix first?

---

## 04 · Observability

### Core concept
Production LLM systems fail in ways that aren't visible in the output. Structured observability makes every call auditable, every cost attributable, and every failure diagnosable.

### The span data model
```python
@dataclass
class Span:
    span_id:       str    # unique ID for this call
    trace_id:      str    # links all spans in one agent run
    name:          str    # "analyst", "writer", "critic"
    prompt:        str    # what was sent
    response:      str    # what came back
    latency_ms:    int    # wall-clock time
    cost_usd:      float  # estimated from token counts
    error:         str    # None if successful
```

### Three pillars

**Logs:** JSONL file with one span per line. Structured so you can `grep`, `jq`, or load into pandas.

**Traces:** Group spans by `trace_id` to see one complete agent run: which steps ran, how long each took, total cost.

**Metrics:** Aggregate over traces:
```python
p95_latency = sorted(latencies)[int(n * 0.95)]
error_rate  = errors / total_traces
cost_total  = sum(t.total_cost_usd() for t in traces)
```

### Alert thresholds (recommended)
| Alert | Threshold | Reason |
|---|---|---|
| Error | Any error | P1 — investigate immediately |
| P95 latency | > 5s | User experience degrades |
| Single-call cost | > $0.01 | Unexpected expensive prompt |
| Error rate | > 1% (rolling) | Systemic failure |

### Why P95 not mean latency
Mean latency masks tail performance. Users at P99 experience 5-10× the mean. Alert on P95 to catch the tail before it becomes a complaint.

### Checkpoint questions
- What is the difference between a span and a trace?
- Why should you alert on P95 latency instead of mean latency?
- What is the minimal set of fields every span must have to be useful for debugging?

---

## 05 · Production System (Capstone)

### Core concept
A production system integrates all components behind clean interfaces, so each part can be tested, swapped, and monitored independently.

### Interface contracts
```python
# Retriever interface
class AnyRetriever:
    def retrieve(self, query: str, top_k_coarse: int, top_k_final: int) -> list[dict]:
        ...

# Agent interface
class AnyAgent:
    def research(self, question: str, sources: list[dict]) -> dict:
        # Must return dict with key "final"
        ...
```

The `ProductionSystem.query()` calls only these two methods — the internals are invisible.

### Production checklist
| Layer | Component | Purpose |
|---|---|---|
| Retrieval | BM25 + Dense + RRF | Broad recall |
| Reranking | Fit-score | Precise top-k |
| Generation | Analyst → Writer → Critic | Quality output |
| Resilience | Retry + CircuitBreaker | Handle failures |
| Budget | TokenBudget | Cost control |
| Quality | LLM-as-judge | Automatic evaluation |
| Observability | SpanLogger + Trace | Auditability |

### Quality vs latency
| Configuration | Latency | Quality |
|---|---|---|
| Dense only + single call | ~500ms | Baseline |
| Hybrid + reranking + single call | ~1.5s | +P@k |
| Hybrid + reranking + multi-agent | ~5s | +Quality |
| + Evaluation | ~7s | +Score |

**Rule:** Start with the simplest configuration that meets your quality bar. Add complexity only when measured metrics show the need.

### Checkpoint questions
- What is the difference between a pipeline and a production system?
- How do you make components independently replaceable without breaking the system?
- What is the minimal observability surface to instrument on day one?
- How do you balance quality (more LLM calls) vs latency for a user-facing product?

---

## Full learning journey: Levels 1–5

```
Level 1  Fundamentals
  Tokenization → Embeddings → Transformers → Similarities → Compression → Trade-offs → RAG

Level 2  Model Control
  Prompting → Structured Outputs → Function Calling → Constrained Generation

Level 3  Agents
  ICL → ReAct → Memory → State Machine → Failure Handling

Level 4  Context
  Long Context → Multi-Agent → Vector Store → Parallel Workflows → MCP Server

Level 5  AI Systems
  Hybrid Search → Reranking → Evaluation → Observability → Production System
```

**End-to-end system lineage:**
```
query
  → HybridRetriever (5.01 + 5.02)
      → BM25 + DenseRetriever + RRF + fit_score_rerank
  → ProductionAgent (L3.05 + L4.02)
      → retry + circuit_breaker + budget
      → analyst → writer → critic → revisor
  → evaluate_generation (5.03)
      → faithfulness + relevance + coverage
  → ObservableClient (5.04)
      → SpanLogger → llm_traces.jsonl
  → ProductionResponse
```

Every component in this chain was built from scratch across Levels 1–5. That's the full stack.
