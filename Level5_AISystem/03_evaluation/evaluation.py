"""
MODULE 5.03 — Evaluation
Concept: You can't improve what you don't measure. Systematic evaluation
         separates guessing from engineering.

Evaluation dimensions:
  - Retrieval quality:   does the retriever find the right documents?
  - Generation quality:  does the generator produce accurate, grounded answers?
  - End-to-end (RAG):    does the combined pipeline answer questions correctly?

Metrics covered:
  - Precision@k:   fraction of retrieved docs that are relevant
  - Recall@k:      fraction of relevant docs that were retrieved
  - MRR:           mean reciprocal rank of first relevant result
  - NDCG:          normalized discounted cumulative gain (position-aware)
  - Faithfulness:  does the answer only use information from the retrieved docs?
  - Relevance:     does the answer address the question asked?
  - Coverage:      does the answer cover all key aspects of the question?

Key questions:
  - Why is NDCG better than P@k for ranked retrieval?
  - What is the difference between faithfulness and accuracy?
  - How do you evaluate without a labeled ground-truth dataset?
"""

import sys, os, json, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import numpy as np
from dataclasses import dataclass, field
from backend.hybrid_client import client

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")

def load_data(filename):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)

KB      = load_data("knowledge_base.json")
QUERIES = load_data("test_questions.json")


# ── Retrieval metrics ──────────────────────────────────────────────────────────

def precision_at_k(retrieved: list[str], relevant: list[str]) -> float:
    relevant_set = set(relevant)
    return sum(1 for r in retrieved if r in relevant_set) / max(len(retrieved), 1)

def recall_at_k(retrieved: list[str], relevant: list[str]) -> float:
    relevant_set = set(relevant)
    return sum(1 for r in retrieved if r in relevant_set) / max(len(relevant_set), 1)

def reciprocal_rank(retrieved: list[str], relevant: list[str]) -> float:
    relevant_set = set(relevant)
    for i, r in enumerate(retrieved):
        if r in relevant_set:
            return 1.0 / (i + 1)
    return 0.0

def dcg(retrieved: list[str], relevant: list[str]) -> float:
    """Discounted Cumulative Gain."""
    relevant_set = set(relevant)
    return sum(
        (1 if r in relevant_set else 0) / math.log2(i + 2)
        for i, r in enumerate(retrieved)
    )

def ndcg(retrieved: list[str], relevant: list[str]) -> float:
    """Normalized DCG: actual DCG / ideal DCG."""
    ideal = dcg(relevant[:len(retrieved)], relevant)
    return dcg(retrieved, relevant) / ideal if ideal > 0 else 0.0

@dataclass
class RetrievalEval:
    query:        str
    precision:    float
    recall:       float
    mrr:          float
    ndcg_score:   float
    retrieved_ids: list[str] = field(default_factory=list)
    relevant_ids:  list[str] = field(default_factory=list)

    def __str__(self):
        return (f"P@k={self.precision:.3f}  R@k={self.recall:.3f}  "
                f"MRR={self.mrr:.3f}  NDCG={self.ndcg_score:.3f}")


def evaluate_retrieval(query: str, retrieved_ids: list[str],
                       relevant_ids: list[str]) -> RetrievalEval:
    return RetrievalEval(
        query        = query,
        precision    = precision_at_k(retrieved_ids, relevant_ids),
        recall       = recall_at_k(retrieved_ids, relevant_ids),
        mrr          = reciprocal_rank(retrieved_ids, relevant_ids),
        ndcg_score   = ndcg(retrieved_ids, relevant_ids),
        retrieved_ids = retrieved_ids,
        relevant_ids  = relevant_ids,
    )


# ── Generation metrics (LLM-as-judge) ─────────────────────────────────────────

@dataclass
class GenerationEval:
    faithfulness: float   # 0-1: is the answer grounded in the sources?
    relevance:    float   # 0-1: does the answer address the question?
    coverage:     float   # 0-1: does the answer cover the key aspects?
    overall:      float   # weighted average

    def __str__(self):
        return (f"faithfulness={self.faithfulness:.2f}  "
                f"relevance={self.relevance:.2f}  "
                f"coverage={self.coverage:.2f}  "
                f"overall={self.overall:.2f}")


def score_dimension(prompt: str) -> float:
    """Ask the LLM to score a single dimension 1-5; normalize to 0-1."""
    result = client.generate(prompt, max_tokens=10)
    try:
        score = float("".join(c for c in result.text.strip() if c.isdigit() or c == "."))
        return min(max(score / 5.0, 0.0), 1.0)
    except (ValueError, TypeError):
        return 0.5


def evaluate_generation(question: str, answer: str, sources: list[dict]) -> GenerationEval:
    """
    LLM-as-judge evaluation across three dimensions.
    Uses separate prompts for each dimension to avoid anchoring bias.
    """
    context = "\n".join(f"[{s['title']}]: {s['text'][:200]}" for s in sources)

    faithfulness = score_dimension(
        f"Rate 1-5: is this answer ONLY based on the provided sources (no hallucination)?\n"
        f"Sources:\n{context}\n\nAnswer: {answer}\n\n"
        f"1=completely hallucinated, 5=entirely grounded. Reply with ONE number only."
    )
    relevance = score_dimension(
        f"Rate 1-5: how directly does this answer address the question?\n"
        f"Question: {question}\nAnswer: {answer}\n\n"
        f"1=completely off-topic, 5=directly answers. Reply with ONE number only."
    )
    coverage = score_dimension(
        f"Rate 1-5: how completely does this answer cover the key aspects of the question?\n"
        f"Question: {question}\nAnswer: {answer}\n\n"
        f"1=misses key aspects, 5=comprehensive. Reply with ONE number only."
    )

    overall = 0.4 * faithfulness + 0.3 * relevance + 0.3 * coverage
    return GenerationEval(faithfulness, relevance, coverage, overall)


# ── RAG pipeline (to evaluate) ─────────────────────────────────────────────────

def _cosine(a, b) -> float:
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

def retrieve_and_answer(question: str, top_k: int = 3) -> tuple[list[dict], str]:
    q_vec    = client.embed(question).vector
    scored   = sorted(
        [(_cosine(q_vec, client.embed(f"{d['title']}: {d['text']}").vector), d) for d in KB],
        reverse=True
    )
    sources  = [d for _, d in scored[:top_k]]
    context  = "\n\n".join(f"[{d['title']}]\n{d['text']}" for d in sources)
    prompt   = (
        f"Answer this question using ONLY the provided sources:\n"
        f"Question: {question}\n\nSOURCES:\n{context}"
    )
    answer = client.generate(prompt, max_tokens=300).text
    return sources, answer


# ── Benchmark runner ───────────────────────────────────────────────────────────

@dataclass
class BenchmarkResult:
    n_queries:        int
    mean_precision:   float
    mean_recall:      float
    mean_mrr:         float
    mean_ndcg:        float
    mean_faithfulness: float
    mean_relevance:   float
    mean_coverage:    float
    mean_overall:     float
    per_query:        list[dict] = field(default_factory=list)

    def report(self) -> str:
        return (
            f"=== BENCHMARK RESULTS ({self.n_queries} queries) ===\n"
            f"Retrieval:\n"
            f"  Precision@k : {self.mean_precision:.3f}\n"
            f"  Recall@k    : {self.mean_recall:.3f}\n"
            f"  MRR         : {self.mean_mrr:.3f}\n"
            f"  NDCG        : {self.mean_ndcg:.3f}\n"
            f"Generation:\n"
            f"  Faithfulness: {self.mean_faithfulness:.3f}\n"
            f"  Relevance   : {self.mean_relevance:.3f}\n"
            f"  Coverage    : {self.mean_coverage:.3f}\n"
            f"  Overall     : {self.mean_overall:.3f}"
        )

def run_benchmark(queries: list[dict], top_k: int = 3) -> BenchmarkResult:
    r_evals, g_evals = [], []

    for q in queries:
        question    = q["question"]
        relevant    = q["relevant_ids"]
        sources, answer = retrieve_and_answer(question, top_k=top_k)
        retrieved_ids   = [s["id"] for s in sources]

        r_eval = evaluate_retrieval(question, retrieved_ids, relevant)
        g_eval = evaluate_generation(question, answer, sources)

        r_evals.append(r_eval)
        g_evals.append(g_eval)
        print(f"  [{question[:45]:<45}]  retrieval: {r_eval}  gen: {g_eval}")

    n = len(queries)
    return BenchmarkResult(
        n_queries        = n,
        mean_precision   = sum(e.precision  for e in r_evals) / n,
        mean_recall      = sum(e.recall     for e in r_evals) / n,
        mean_mrr         = sum(e.mrr        for e in r_evals) / n,
        mean_ndcg        = sum(e.ndcg_score for e in r_evals) / n,
        mean_faithfulness= sum(e.faithfulness for e in g_evals) / n,
        mean_relevance   = sum(e.relevance    for e in g_evals) / n,
        mean_coverage    = sum(e.coverage     for e in g_evals) / n,
        mean_overall     = sum(e.overall      for e in g_evals) / n,
        per_query        = [
            {"question": q["question"], "retrieval": str(r), "generation": str(g)}
            for q, r, g in zip(queries, r_evals, g_evals)
        ],
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Provider: {client.status()['active_provider']}\n")

    # Single query walkthrough
    print("=== 1. SINGLE QUERY WALKTHROUGH ===")
    q        = QUERIES[0]
    sources, answer = retrieve_and_answer(q["question"], top_k=3)
    r_ids    = [s["id"] for s in sources]

    r_eval = evaluate_retrieval(q["question"], r_ids, q["relevant_ids"])
    g_eval = evaluate_generation(q["question"], answer, sources)

    print(f"Q: {q['question']}")
    print(f"Retrieved: {r_ids}  (relevant: {q['relevant_ids']})")
    print(f"Retrieval: {r_eval}")
    print(f"Answer: {answer[:200]}...")
    print(f"Generation: {g_eval}")

    # Full benchmark
    print("\n=== 2. FULL BENCHMARK ===")
    results = run_benchmark(QUERIES, top_k=3)
    print(f"\n{results.report()}")

    # Save results
    path = os.path.join(DATA_DIR, "eval_results.json")
    with open(path, "w") as f:
        json.dump({
            "summary": {
                "mean_precision": results.mean_precision,
                "mean_mrr":       results.mean_mrr,
                "mean_ndcg":      results.mean_ndcg,
                "mean_overall":   results.mean_overall,
            },
            "per_query": results.per_query,
        }, f, indent=2)
    print(f"\nResults saved to {path}")


if __name__ == "__main__":
    main()
