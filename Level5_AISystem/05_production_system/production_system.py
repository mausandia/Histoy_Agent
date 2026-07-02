"""
MODULE 5.05 — Production AI System (Capstone)
Concept: Production systems combine every layer: retrieval, agents, memory,
         failure handling, evaluation, and observability into one coherent system.

This module is the capstone. It wires together:
  - Hybrid search (5.01):     BM25 + dense + RRF retrieval
  - Reranking (5.02):         two-stage coarse → precise retrieval
  - Evaluation (5.03):        automatic quality scoring per query
  - Observability (5.04):     every call traced, costed, and logged
  - Multi-agent (L4.02):      orchestrator + specialist agents
  - Failure handling (L3.05): retry + fallback + circuit breaker
  - Memory (L3.03):           session-scoped fact storage

System architecture:
  Request → [HybridRetriever + Reranker] → [Multi-agent team] → [Evaluator] → Response
                                                    ↑
                                        [ObservableClient + SpanLogger]

Key questions:
  - What is the difference between a pipeline and a system?
  - How do you make each component independently replaceable?
  - What is the minimal observability surface for production?
  - How do you balance quality (more agents, reranking) vs latency?
"""

import sys, os, json, time, importlib.util
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import numpy as np
from dataclasses import dataclass, field
from backend.hybrid_client import client

# Load sibling modules by file path (avoids digit-prefix import restriction)
def _load(rel_path: str, name: str):
    base = os.path.join(os.path.dirname(__file__), "../..")
    spec = importlib.util.spec_from_file_location(name, os.path.join(base, rel_path))
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_obs  = _load("Level5_AISystem/04_observability/observability.py",  "observability")
_hs   = _load("Level5_AISystem/01_hybrid_search/hybrid_search.py",  "hybrid_search")
_rr   = _load("Level5_AISystem/02_reranking/reranking.py",          "reranking")
_ev   = _load("Level5_AISystem/03_evaluation/evaluation.py",        "evaluation")
_fh   = _load("Level3_Agents/05_failure_handling/failure_handling.py", "failure_handling")

ObservableClient   = _obs.ObservableClient
SpanLogger         = _obs.SpanLogger
MetricsAggregator  = _obs.MetricsAggregator
Trace              = _obs.Trace

BM25Retriever      = _hs.BM25Retriever
DenseRetriever     = _hs.DenseRetriever
rrf_merge          = _hs.rrf_merge

fit_score_rerank   = _rr.fit_score_rerank

evaluate_generation = _ev.evaluate_generation

with_retry         = _fh.with_retry
RetryConfig        = _fh.RetryConfig
CircuitBreaker     = _fh.CircuitBreaker
TokenBudget        = _fh.TokenBudget

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")
LOG_PATH = os.path.join(DATA_DIR, "production_traces.jsonl")

def load_data(filename):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)

KB      = load_data("knowledge_base.json")
QUERIES = load_data("test_questions.json")


# ── Production retriever ───────────────────────────────────────────────────────

class ProductionRetriever:
    """
    Two-stage retriever:
    Stage 1: BM25 + dense + RRF (broad recall, fast)
    Stage 2: LLM reranker (precise, slower)
    """

    def __init__(self, corpus: list[dict]):
        print("  [Retriever] Building BM25 index...")
        self.bm25  = BM25Retriever(corpus)
        print("  [Retriever] Building dense index...")
        self.dense = DenseRetriever(corpus)
        self.corpus = corpus

    def retrieve(self, query: str, top_k_coarse: int = 8, top_k_final: int = 3) -> list[dict]:
        bm25_r  = self.bm25.retrieve(query, top_k=top_k_coarse)
        dense_r = self.dense.retrieve(query, top_k=top_k_coarse)
        merged  = rrf_merge([bm25_r, dense_r], k=60)
        coarse  = [doc for _, doc in merged[:top_k_coarse]]
        reranked = fit_score_rerank(query, coarse)
        return [doc for _, doc in reranked[:top_k_final]]


# ── Production agent ───────────────────────────────────────────────────────────

class ProductionAgent:
    """
    Resilient history research agent with:
    - Observable LLM client (every call traced)
    - Retry + fallback on LLM failure
    - Circuit breaker for sustained outages
    - Token budget enforcement
    """

    def __init__(self, obs_client: ObservableClient, budget: TokenBudget):
        self.obs    = obs_client
        self.budget = budget
        self.cb     = CircuitBreaker(failure_threshold=3, reset_timeout=30.0)

    def _safe_generate(self, prompt: str, span_name: str, max_tokens: int = 300) -> str:
        if not self.budget.consume(max_tokens):
            remaining = self.budget.remaining()
            if remaining < 50:
                return "[Budget exhausted — skipping this step]"
            max_tokens = remaining

        @with_retry(RetryConfig(max_attempts=3, base_delay_s=0.5))
        def _call():
            return self.cb.call(
                self.obs.generate,
                prompt, max_tokens=max_tokens, span_name=span_name
            )
        try:
            result = _call()
            return result.text
        except Exception as e:
            return f"[Generation failed: {e}]"

    def research(self, question: str, sources: list[dict]) -> dict:
        """Run a lightweight 3-agent pipeline: analyst → writer → critic."""
        context = "\n\n".join(f"[{d['title']}]\n{d['text']}" for d in sources)

        analysis = self._safe_generate(
            f"Analyze and synthesize for the question: {question}\n\nSources:\n{context}\n\n"
            f"Cover: main causes, key dates, consequences.",
            span_name="analyst", max_tokens=400,
        )
        draft = self._safe_generate(
            f"Convert to a concise report with: executive summary, 3 bullet findings, "
            f"2-sentence conclusion.\n\nAnalysis:\n{analysis}",
            span_name="writer", max_tokens=300,
        )
        critique = self._safe_generate(
            f"Flag any factual errors or unsupported claims in this report (2 sentences max):\n{draft}",
            span_name="critic", max_tokens=100,
        )
        final = self._safe_generate(
            f"Apply this critique and produce the improved final report:\n\n"
            f"Report:\n{draft}\n\nCritique:\n{critique}",
            span_name="revisor", max_tokens=300,
        )
        return {
            "analysis":  analysis,
            "draft":     draft,
            "critique":  critique,
            "final":     final,
        }


# ── Production system ──────────────────────────────────────────────────────────

@dataclass
class ProductionResponse:
    question:    str
    answer:      str
    sources:     list[str]
    eval_scores: dict
    trace_id:    str
    latency_ms:  int
    cost_usd:    float
    budget_status: str

class ProductionSystem:
    """
    Complete production history research system.
    Instantiate once; call `query()` for each request.
    """

    def __init__(self, token_budget: int = 5000):
        self.logger    = SpanLogger(LOG_PATH)
        self.obs       = ObservableClient(self.logger)
        self.retriever = ProductionRetriever(KB)
        self.budget    = TokenBudget(max_tokens=token_budget)
        self.agent     = ProductionAgent(self.obs, self.budget)
        self.traces: list[Trace] = []

    def query(self, question: str, evaluate: bool = True) -> ProductionResponse:
        t0    = time.time()
        trace = self.obs.start_trace(f"query: {question[:50]}")

        # Stage 1: retrieve
        sources = self.retriever.retrieve(question, top_k_coarse=6, top_k_final=3)
        source_ids = [s["id"] for s in sources]

        # Stage 2: generate
        result = self.agent.research(question, sources)
        answer = result["final"]

        # Stage 3: evaluate
        eval_scores = {}
        if evaluate:
            g_eval = evaluate_generation(question, answer, sources)
            eval_scores = {
                "faithfulness": g_eval.faithfulness,
                "relevance":    g_eval.relevance,
                "coverage":     g_eval.coverage,
                "overall":      g_eval.overall,
            }

        self.obs.finish_trace()
        self.traces.append(trace)

        return ProductionResponse(
            question     = question,
            answer       = answer,
            sources      = source_ids,
            eval_scores  = eval_scores,
            trace_id     = trace.trace_id,
            latency_ms   = int((time.time() - t0) * 1000),
            cost_usd     = trace.total_cost_usd(),
            budget_status= self.budget.status(),
        )

    def metrics(self) -> dict:
        return MetricsAggregator.from_traces(self.traces)

    def log_summary(self) -> dict:
        return MetricsAggregator.from_log(self.logger)


# ── Main ──────────────────────────────────────────────────────────────────────

DEMO_QUESTIONS = [
    "What were the main causes of the Roman Empire's decline?",
    "How did the Silk Road influence cultural exchange between East and West?",
    "What were the long-term consequences of the Mongol invasions?",
]

def main():
    print(f"Provider: {client.status()['active_provider']}\n")
    print("=== INITIALIZING PRODUCTION SYSTEM ===")
    system = ProductionSystem(token_budget=8000)
    print(f"System ready. Budget: {system.budget.status()}\n")

    # Run queries
    print("=== PROCESSING QUERIES ===")
    responses = []
    for q in DEMO_QUESTIONS:
        print(f"\nQ: {q}")
        resp = system.query(q, evaluate=True)
        responses.append(resp)
        print(f"  Trace    : {resp.trace_id}")
        print(f"  Sources  : {resp.sources}")
        print(f"  Latency  : {resp.latency_ms}ms  Cost: ${resp.cost_usd:.5f}")
        print(f"  Budget   : {resp.budget_status}")
        if resp.eval_scores:
            print(f"  Quality  : overall={resp.eval_scores.get('overall', 0):.2f}  "
                  f"faithfulness={resp.eval_scores.get('faithfulness', 0):.2f}")
        print(f"  Answer   : {resp.answer[:150]}...")

    # System metrics
    print("\n=== SYSTEM METRICS ===")
    metrics = system.metrics()
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # Log summary
    print("\n=== LOG SUMMARY ===")
    log_summary = system.log_summary()
    for k, v in log_summary.items():
        print(f"  {k}: {v}")

    # Save all responses
    path = os.path.join(DATA_DIR, "production_responses.json")
    with open(path, "w") as f:
        json.dump([
            {
                "question":   r.question,
                "answer":     r.answer[:400],
                "sources":    r.sources,
                "eval":       r.eval_scores,
                "latency_ms": r.latency_ms,
                "cost_usd":   r.cost_usd,
                "trace_id":   r.trace_id,
            }
            for r in responses
        ], f, indent=2)
    print(f"\nResponses saved to {path}")


if __name__ == "__main__":
    main()
