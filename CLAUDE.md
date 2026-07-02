# CLAUDE.md — AI Engineering Project Context

This file is loaded automatically by Claude Code at session start.
It captures everything needed to resume work without re-reading the codebase.

---

## Project Status: ALL LEVELS COMPLETE ✅

Five-level AI Engineering curriculum using Universal History as the domain.
Each level has: `*.py` scripts + `notebook.ipynb` + `PRACTICE.md`.

| Level | Directory | Status | Key Concept |
|---|---|---|---|
| 1 | `Level1_Fundamentals/` | ✅ complete | tokenization, embeddings, RAG, metrics |
| 2 | `Level2_ModelControl/` | ✅ complete | prompting, structured outputs, tool use |
| 3 | `Level3_Agents/` | ✅ complete | ReAct, memory, state machine, failure handling |
| 4 | `Level4_Context/` | ✅ complete | long context, multi-agent, ChromaDB, MCP |
| 5 | `Level5_AISystem/` | ✅ complete | hybrid search, reranking, evals, observability, production |

`history_system/` holds the living product: v1_search → v2_structured → v3_agent → v4_workflow → v5_production.

---

## Architecture

### HybridClient (`backend/hybrid_client.py`)
- Tries Ollama first → falls back to Anthropic API
- `client = HybridClient()` singleton imported by all modules
- Embedding fallback: tries `voyageai` SDK → numpy bag-of-words 768d (deterministic, L2-normalized)
- `client.status()` shows active provider

### Shared Pydantic schemas (`backend/schemas.py`)
- `HistoricalEvent`, `Empire`, `HistoricalFigure`, `CausalityChain`, `ResearchQuery`
- Used by L2+ modules; instructor library wraps Anthropic client

### Cross-module imports
Directories start with digits (`01_`, `02_`…) — invalid as Python dotted imports.
**Always use `importlib.util.spec_from_file_location()`:**
```python
def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
```
This pattern is used in `Level5_AISystem/05_production_system/production_system.py` and `evals/run_evals.py`.

---

## Key Technical Decisions

### Data loading
- `data/*.json` files are the shared knowledge base (8-entry `knowledge_base.json`, etc.)
- Modules load data via `load_data(filename)` helper — each module defines its own; no shared util (intentional, keeps modules self-contained for learning)

### Models
```
Local (Ollama):   llama3.2:3b (fast), llama3.2:8b (quality), nomic-embed-text (embeddings)
Cloud (Anthropic): claude-haiku-4-5-20251001 (cheap/fast), claude-sonnet-4-6 (quality)
```
All configurable via `.env` — `LOCAL_MODEL`, `EMBED_MODEL`, `CLOUD_MODEL`.

### Notebook format
Notebooks use a **custom cell format** (not standard Jupyter JSON):
```
<cell id="uid"><cell_type>markdown</cell_type>
# Heading
content
<cell id="uid">

<cell id="uid">
python_code_here()
<cell id="uid">
```
Keep this format when adding or editing notebooks.

---

## Evals

```bash
python evals/run_evals.py --l1           # L1 retrieval: MAP@3, MRR
python evals/run_evals.py --l2           # L2 structured: field/list/content accuracy
python evals/run_evals.py --l1 --compare # diff current vs baseline, flags ≥5% regressions
```

Baselines (locked):
- `l1_retrieval_baseline.json` → MAP@3=0.4167, MAR@3=0.875, MRR=0.875
- `l2_structured_accuracy.json` → schema_compliance=1.0, field_coverage=0.9375, content_accuracy=0.8125

Era enum comparison in scorer uses `hasattr(obj.era, 'value')` guard — resilient to enum changes.

---

## Level-by-Level Module Map

### L1 Fundamentals (`Level1_Fundamentals/`)
```
01_tokenization/tokenization.py         — BPE vs WordPiece token costs
02_embeddings/embeddings.py             — civilization clusters, PCA → clusters_pca.png
03_transformers/transformers_attention.py — BERT attention heatmaps → attention_L6_H1.png
04_similarities/similarities.py         — cosine/euclidean/dot-product semantic search
05_text_compression/text_compression.py — fixed/sentence/paragraph chunking
06_tradeoffs/tradeoffs.py               — speed/quality/cost benchmarks → benchmark_results.json
07_statistical_inference/rag_pipeline.py — RAG: embed→retrieve→generate, P@k/MRR
```

### L2 Model Control (`Level2_ModelControl/`)
```
01_advanced_prompting/advanced_prompting.py   — zero-shot, few-shot, CoT, self-consistency
02_structured_outputs/structured_outputs.py   — instructor+Pydantic → HistoricalEvent/Empire/Figure
03_function_calling/function_calling.py       — Anthropic tool_use, 5 history research tools
04_constrained_generation/constrained_generation.py — grammar constraints, validation loops
```
Data: `data/few_shot_examples.json`, `data/tool_definitions.json`
Generated: `data/structured_events.json` (runtime)

### L3 Agents (`Level3_Agents/`)
```
01_in_context_learning/in_context_learning.py — dynamic/random/keyword example selection
02_react_agent/react_agent.py                 — ReAct loop: Thought→Action→Observation
03_memory/memory.py                           — sliding window + SQLite LTM + semantic + episodic
04_state_management/state_management.py       — ResearchState machine: init→search→analyze→write→review→done
05_failure_handling/failure_handling.py       — @with_retry, CircuitBreaker, FallbackChain, TokenBudget
```
Data: `data/icl_examples.json` (15 Q&A with metadata)
Generated: `data/agent_memory.db` (SQLite, runtime), `data/react_traces.json` (runtime)

### L4 Context (`Level4_Context/`)
```
01_long_context/long_context.py         — truncate+summarize, map-reduce, hierarchical, sliding window
02_multi_agent/multi_agent.py           — orchestrator→searcher/analyst/writer/critic/revisor
03_vector_store/vector_store.py         — HistoryVectorStore (ChromaDB), SessionMemoryStore, rag_answer()
04_parallel_workflows/parallel_workflows.py — asyncio TaskDAG, fan-out, scatter-gather, async map-reduce
05_mcp_server/mcp_server.py             — FastMCP: 6 tools + 1 resource + 1 prompt, stdio transport
```
Generated: `data/chroma_db/` (runtime, ChromaDB persistent store)
New deps: `chromadb>=0.4.0`, `mcp>=1.0.0`

### L5 AI Systems (`Level5_AISystem/`)
```
01_hybrid_search/hybrid_search.py       — BM25Retriever (k1=1.5, b=0.75) + DenseRetriever + RRF (k=60)
02_reranking/reranking.py               — pointwise/listwise/fit-score LLM reranker, two_stage_retrieve()
03_evaluation/evaluation.py             — P@k, R@k, RR, DCG, NDCG, LLM-as-judge (faithfulness/relevance/coverage)
04_observability/observability.py       — Span dataclass, ObservableClient wraps HybridClient, MetricsAggregator
05_production_system/production_system.py — ProductionRetriever + ProductionAgent (circuit breaker + budget) + ProductionSystem
```
Generated: `data/llm_traces.jsonl`, `data/production_traces.jsonl`, `data/eval_results.json`, `data/production_responses.json`
All implemented from scratch — no new pip deps.

---

## Environment Setup

```bash
# Start Ollama
ollama serve
ollama pull llama3.2:3b && ollama pull nomic-embed-text

# Python
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# API key (needed for L2+ cloud features and evals)
cp .env.example .env   # then set ANTHROPIC_API_KEY
```

---

## What's Left / Next Ideas

The curriculum is complete. Possible extensions:
- **L6 — Fine-tuning**: LoRA fine-tuning on history QA pairs
- **L6 — Deployment**: FastAPI wrapper around `history_system/v5_production.py`
- **Eval expansion**: add L3 (agent task completion) and L4 (retrieval with ChromaDB) eval cases to `run_evals.py`
- **Notebook execution**: convert custom notebook format to standard `.ipynb` JSON for Jupyter compatibility
