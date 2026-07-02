"""
MODULE 5.02 — Reranking
Concept: Two-stage retrieval separates recall from precision.
         Stage 1 (fast): retrieve broad candidate set (top-20)
         Stage 2 (slow): rerank candidates by relevance → precise top-5

Reranking strategies:
  - LLM-as-reranker:    ask the LLM to score each candidate 1-10
  - Pointwise scoring:  score each document independently
  - Listwise scoring:   score all documents together (compare & rank)
  - Cross-encoder:      dedicated model trained for relevance scoring

Key questions:
  - Why is two-stage retrieval more efficient than one-stage with a cross-encoder?
  - What is the trade-off between pointwise and listwise reranking?
  - When does reranking hurt? (low-quality candidate set, high latency budget)
"""

import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import numpy as np
from dataclasses import dataclass
from backend.hybrid_client import client

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")

def load_data(filename):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)

KB      = load_data("knowledge_base.json")
QUERIES = load_data("test_questions.json")


# ── First-stage retrieval (coarse) ─────────────────────────────────────────────

def _cosine(a, b) -> float:
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

def first_stage_retrieve(query: str, top_k: int = 8) -> list[dict]:
    """Fast dense retrieval to build a candidate set."""
    q_vec  = client.embed(query).vector
    scored = [(
        _cosine(q_vec, client.embed(f"{d['title']}: {d['text']}").vector), d
    ) for d in KB]
    return [d for _, d in sorted(scored, reverse=True)[:top_k]]


# ── Reranker 1: Pointwise LLM scoring ─────────────────────────────────────────

def pointwise_rerank(query: str, candidates: list[dict]) -> list[tuple[float, dict]]:
    """
    Score each document independently on a 1-10 scale.
    Advantage: parallelizable, simple.
    Disadvantage: scores aren't calibrated across documents.
    """
    scored = []
    for doc in candidates:
        prompt = (
            f"Rate the relevance of this document to the query on a scale of 1-10.\n"
            f"Query: {query}\n"
            f"Document: [{doc['title']}] {doc['text'][:300]}\n\n"
            f"Respond with ONLY a number from 1 to 10."
        )
        result = client.generate(prompt, max_tokens=5)
        try:
            score = float("".join(c for c in result.text.strip() if c.isdigit() or c == "."))
            score = min(max(score, 1.0), 10.0)
        except (ValueError, TypeError):
            score = 5.0
        scored.append((score, doc))

    return sorted(scored, reverse=True)


# ── Reranker 2: Listwise LLM scoring ──────────────────────────────────────────

def listwise_rerank(query: str, candidates: list[dict]) -> list[tuple[float, dict]]:
    """
    Present all candidates to the LLM at once; ask it to produce a ranked order.
    Advantage: the model can compare documents directly.
    Disadvantage: not parallelizable, uses more tokens.
    """
    numbered = "\n".join(
        f"[{i+1}] {d['title']}: {d['text'][:150]}"
        for i, d in enumerate(candidates)
    )
    prompt = (
        f"Rank these {len(candidates)} documents by relevance to the query.\n"
        f"Query: {query}\n\n"
        f"Documents:\n{numbered}\n\n"
        f"Return ONLY a comma-separated list of numbers in order of relevance "
        f"(most relevant first). Example: 3,1,5,2,4"
    )
    result = client.generate(prompt, max_tokens=50)
    try:
        order = [int(x.strip()) - 1 for x in result.text.strip().split(",")]
        order = [i for i in order if 0 <= i < len(candidates)]
        # Include any unranked docs at the end
        remaining = [i for i in range(len(candidates)) if i not in order]
        order += remaining
    except (ValueError, IndexError):
        order = list(range(len(candidates)))

    n = len(candidates)
    return [(n - rank, candidates[i]) for rank, i in enumerate(order)]


# ── Reranker 3: Query-document fit scoring ─────────────────────────────────────

def fit_score_rerank(query: str, candidates: list[dict]) -> list[tuple[float, dict]]:
    """
    Ask the LLM: 'Does this document help answer the query? Yes/Partial/No'
    Map to scores: Yes=3, Partial=2, No=1.
    Cheaper than 1-10 scoring, good for binary relevance tasks.
    """
    scored = []
    for doc in candidates:
        prompt = (
            f"Does the following document help answer the query?\n"
            f"Query: {query}\n"
            f"Document: {doc['title']}: {doc['text'][:200]}\n\n"
            f"Respond with one word: Yes, Partial, or No."
        )
        result = client.generate(prompt, max_tokens=5)
        answer = result.text.strip().lower()
        score  = {"yes": 3.0, "partial": 2.0, "no": 1.0}.get(answer[:3], 2.0)
        scored.append((score, doc))

    return sorted(scored, key=lambda x: x[0], reverse=True)


# ── Two-stage pipeline ─────────────────────────────────────────────────────────

@dataclass
class RetrievalResult:
    query:          str
    stage1_ids:     list[str]
    reranked_ids:   list[str]
    strategy:       str
    stage1_calls:   int = 0
    rerank_calls:   int = 0

def two_stage_retrieve(query: str, top_k_stage1: int = 8, top_k_final: int = 3,
                       strategy: str = "pointwise") -> RetrievalResult:
    """
    Stage 1: Fast dense retrieval (broad recall)
    Stage 2: LLM reranking (precise top-k)
    """
    candidates = first_stage_retrieve(query, top_k=top_k_stage1)

    if strategy == "pointwise":
        reranked = pointwise_rerank(query, candidates)
    elif strategy == "listwise":
        reranked = listwise_rerank(query, candidates)
    else:
        reranked = fit_score_rerank(query, candidates)

    stage1_ids   = [d["id"] for d in candidates]
    reranked_ids = [d["id"] for _, d in reranked[:top_k_final]]

    return RetrievalResult(
        query        = query,
        stage1_ids   = stage1_ids,
        reranked_ids = reranked_ids,
        strategy     = strategy,
        stage1_calls = 1,
        rerank_calls = len(candidates) if strategy != "listwise" else 1,
    )


# ── Evaluation helpers ─────────────────────────────────────────────────────────

def precision_at_k(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
    hits = sum(1 for r in retrieved_ids if r in set(relevant_ids))
    return hits / max(len(retrieved_ids), 1)

def reciprocal_rank(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
    for i, rid in enumerate(retrieved_ids):
        if rid in set(relevant_ids):
            return 1.0 / (i + 1)
    return 0.0


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Provider: {client.status()['active_provider']}\n")

    query    = QUERIES[0]["question"]
    relevant = QUERIES[0]["relevant_ids"]
    print(f"Query   : {query}")
    print(f"Relevant: {relevant}\n")

    # Stage 1 baseline (no reranking)
    print("=== STAGE 1 (dense, no reranking) ===")
    stage1 = first_stage_retrieve(query, top_k=3)
    stage1_ids = [d["id"] for d in stage1]
    print(f"Results : {stage1_ids}")
    print(f"P@3={precision_at_k(stage1_ids, relevant):.3f}  MRR={reciprocal_rank(stage1_ids, relevant):.3f}")

    # Stage 2: fit-score reranking (fastest / cheapest)
    print("\n=== STAGE 2 — FIT-SCORE RERANKING ===")
    r = two_stage_retrieve(query, top_k_stage1=6, top_k_final=3, strategy="fit_score")
    print(f"Stage 1 → {r.stage1_ids}")
    print(f"Reranked → {r.reranked_ids}  (calls: {r.rerank_calls})")
    print(f"P@3={precision_at_k(r.reranked_ids, relevant):.3f}  MRR={reciprocal_rank(r.reranked_ids, relevant):.3f}")

    # Stage 2: listwise reranking (one call, holistic)
    print("\n=== STAGE 2 — LISTWISE RERANKING ===")
    r = two_stage_retrieve(query, top_k_stage1=6, top_k_final=3, strategy="listwise")
    print(f"Stage 1 → {r.stage1_ids}")
    print(f"Reranked → {r.reranked_ids}  (calls: {r.rerank_calls})")
    print(f"P@3={precision_at_k(r.reranked_ids, relevant):.3f}  MRR={reciprocal_rank(r.reranked_ids, relevant):.3f}")

    # Benchmark across all test questions
    print("\n=== BENCHMARK: dense vs reranked ===")
    strategies = ["fit_score", "listwise"]
    for q in QUERIES:
        baseline = first_stage_retrieve(q["question"], top_k=3)
        b_ids    = [d["id"] for d in baseline]
        print(f"\n  Q: {q['question'][:55]}")
        print(f"  Baseline P@3={precision_at_k(b_ids, q['relevant_ids']):.2f}  MRR={reciprocal_rank(b_ids, q['relevant_ids']):.2f}")
        for strat in strategies:
            r = two_stage_retrieve(q["question"], top_k_stage1=6, top_k_final=3, strategy=strat)
            print(f"  {strat:<12} P@3={precision_at_k(r.reranked_ids, q['relevant_ids']):.2f}  MRR={reciprocal_rank(r.reranked_ids, q['relevant_ids']):.2f}")


if __name__ == "__main__":
    main()
