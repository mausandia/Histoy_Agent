"""
MODULE 5.01 — Hybrid Search
Concept: Neither keyword nor vector search is universally superior.
         Combining both via Reciprocal Rank Fusion (RRF) consistently
         outperforms either alone.

Search modalities:
  - BM25 (sparse): exact keyword matching, fast, no embeddings needed
  - Dense (vector): semantic similarity, handles synonyms and paraphrasing
  - Hybrid (RRF):   merge ranked lists from both — best of both worlds

Key questions:
  - Why does BM25 outperform dense search on exact entity names?
  - Why does dense search outperform BM25 on paraphrased queries?
  - What is RRF and why is it robust across different scoring scales?
  - What is the optimal k constant in RRF?
"""

import sys, os, json, math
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


# ── BM25 retrieval ─────────────────────────────────────────────────────────────

class BM25Retriever:
    """
    Okapi BM25: probabilistic keyword relevance scoring.
    Handles TF saturation (k1) and document length normalization (b).
    """

    def __init__(self, corpus: list[dict], k1: float = 1.5, b: float = 0.75):
        self.docs  = corpus
        self.k1    = k1
        self.b     = b
        self.N     = len(corpus)
        self.texts = [f"{d['title']} {d['text']}".lower().split() for d in corpus]
        self.avgdl = sum(len(t) for t in self.texts) / max(self.N, 1)
        self._build_index()

    def _build_index(self):
        from collections import Counter, defaultdict
        self.df: dict[str, int] = defaultdict(int)
        self.tf: list[dict]     = []
        for tokens in self.texts:
            counts = Counter(tokens)
            self.tf.append(counts)
            for term in counts:
                self.df[term] += 1

    def _idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log((self.N - df + 0.5) / (df + 0.5) + 1)

    def score(self, query: str, doc_idx: int) -> float:
        tokens = query.lower().split()
        dl     = len(self.texts[doc_idx])
        s      = 0.0
        for term in tokens:
            tf  = self.tf[doc_idx].get(term, 0)
            idf = self._idf(term)
            s  += idf * (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

    def retrieve(self, query: str, top_k: int = 10) -> list[tuple[float, dict]]:
        scored = [(self.score(query, i), self.docs[i]) for i in range(self.N)]
        return sorted(scored, reverse=True)[:top_k]


# ── Dense retrieval ────────────────────────────────────────────────────────────

class DenseRetriever:
    """Embedding-based semantic retrieval using cosine similarity."""

    def __init__(self, corpus: list[dict]):
        self.docs    = corpus
        self.vectors = self._embed_all()

    def _embed_all(self) -> list[list[float]]:
        print("  Embedding corpus for dense retrieval...")
        return [client.embed(f"{d['title']}: {d['text']}").vector for d in self.docs]

    def _cosine(self, a, b) -> float:
        a, b = np.array(a), np.array(b)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

    def retrieve(self, query: str, top_k: int = 10) -> list[tuple[float, dict]]:
        q_vec  = client.embed(query).vector
        scored = [(self._cosine(q_vec, v), self.docs[i]) for i, v in enumerate(self.vectors)]
        return sorted(scored, reverse=True)[:top_k]


# ── Reciprocal Rank Fusion ─────────────────────────────────────────────────────

def rrf_merge(rankings: list[list[tuple[float, dict]]],
              k: int = 60) -> list[tuple[float, dict]]:
    """
    Reciprocal Rank Fusion: merge N ranked lists into one.

    Score formula: RRF(d) = Σ 1 / (k + rank(d))
    where rank(d) is the 1-based position of document d in each list.

    k=60 is the standard constant (empirically robust across tasks).
    It prevents the top-ranked document from dominating by capping max contribution at 1/61.
    """
    scores: dict[str, float] = {}
    id_to_doc: dict[str, dict] = {}

    for ranked_list in rankings:
        for rank, (_, doc) in enumerate(ranked_list, start=1):
            doc_id = doc["id"]
            scores[doc_id]   = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            id_to_doc[doc_id] = doc

    merged = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(score, id_to_doc[doc_id]) for doc_id, score in merged]


# ── Evaluation metrics ─────────────────────────────────────────────────────────

@dataclass
class RetrievalMetrics:
    precision_at_k: float
    recall_at_k:    float
    reciprocal_rank: float

    def __str__(self):
        return (f"P@k={self.precision_at_k:.3f}  "
                f"R@k={self.recall_at_k:.3f}  "
                f"RR={self.reciprocal_rank:.3f}")

def evaluate_retrieval(retrieved: list[dict], relevant_ids: list[str]) -> RetrievalMetrics:
    retrieved_ids = [d["id"] for d in retrieved]
    relevant_set  = set(relevant_ids)
    hits          = [1 if rid in relevant_set else 0 for rid in retrieved_ids]

    precision = sum(hits) / max(len(hits), 1)
    recall    = sum(hits) / max(len(relevant_set), 1)

    rr = 0.0
    for i, h in enumerate(hits):
        if h:
            rr = 1.0 / (i + 1)
            break

    return RetrievalMetrics(precision, recall, rr)


# ── Hybrid retriever (combined) ────────────────────────────────────────────────

class HybridRetriever:
    """One-stop retriever: BM25 + dense + RRF fusion."""

    def __init__(self, corpus: list[dict]):
        self.bm25  = BM25Retriever(corpus)
        self.dense = DenseRetriever(corpus)

    def retrieve(self, query: str, top_k: int = 5, rrf_k: int = 60) -> list[dict]:
        bm25_results  = self.bm25.retrieve(query, top_k=top_k * 2)
        dense_results = self.dense.retrieve(query, top_k=top_k * 2)
        merged        = rrf_merge([bm25_results, dense_results], k=rrf_k)
        return [doc for _, doc in merged[:top_k]]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Provider: {client.status()['active_provider']}\n")

    print("Building retrievers...")
    bm25   = BM25Retriever(KB)
    hybrid = HybridRetriever(KB)  # builds dense internally

    print("\n=== 1. BM25 vs DENSE vs HYBRID ===")
    test_queries = [
        ("476 CE Roman Empire Romulus",      ["kb_001"]),  # exact entity — BM25 advantage
        ("civilizations that fell suddenly", ["kb_001", "kb_003"]),  # semantic — dense advantage
        ("trade routes connecting east west", ["kb_005", "kb_007"]),
    ]

    for query, relevant in test_queries:
        bm25_results   = [d for _, d in bm25.retrieve(query, top_k=3)]
        dense_results  = [d for _, d in hybrid.dense.retrieve(query, top_k=3)]
        hybrid_results = hybrid.retrieve(query, top_k=3)

        bm25_m   = evaluate_retrieval(bm25_results, relevant)
        dense_m  = evaluate_retrieval(dense_results, relevant)
        hybrid_m = evaluate_retrieval(hybrid_results, relevant)

        print(f"\nQuery: '{query[:60]}'")
        print(f"  BM25   : {bm25_m}  → {[d['id'] for d in bm25_results]}")
        print(f"  Dense  : {dense_m}  → {[d['id'] for d in dense_results]}")
        print(f"  Hybrid : {hybrid_m}  → {[d['id'] for d in hybrid_results]}")

    print("\n=== 2. RRF k SENSITIVITY ===")
    query   = "causes of imperial collapse"
    relevant = ["kb_001", "kb_003"]
    for k in [10, 30, 60, 120]:
        bm25_r  = bm25.retrieve(query, top_k=6)
        dense_r = hybrid.dense.retrieve(query, top_k=6)
        merged  = rrf_merge([bm25_r, dense_r], k=k)
        docs    = [d for _, d in merged[:3]]
        m       = evaluate_retrieval(docs, relevant)
        print(f"  RRF k={k:>3}: {m}")

    print("\n=== 3. BENCHMARK ACROSS ALL TEST QUESTIONS ===")
    total_bm25   = RetrievalMetrics(0, 0, 0)
    total_hybrid = RetrievalMetrics(0, 0, 0)
    n            = len(QUERIES)

    for q in QUERIES:
        query    = q["question"]
        relevant = q["relevant_ids"]

        bm25_docs   = [d for _, d in bm25.retrieve(query, top_k=3)]
        hybrid_docs = hybrid.retrieve(query, top_k=3)

        bm25_m   = evaluate_retrieval(bm25_docs, relevant)
        hybrid_m = evaluate_retrieval(hybrid_docs, relevant)

        total_bm25.precision_at_k   += bm25_m.precision_at_k / n
        total_bm25.recall_at_k      += bm25_m.recall_at_k / n
        total_bm25.reciprocal_rank  += bm25_m.reciprocal_rank / n
        total_hybrid.precision_at_k += hybrid_m.precision_at_k / n
        total_hybrid.recall_at_k    += hybrid_m.recall_at_k / n
        total_hybrid.reciprocal_rank+= hybrid_m.reciprocal_rank / n

    print(f"  BM25   (mean): {total_bm25}")
    print(f"  Hybrid (mean): {total_hybrid}")


if __name__ == "__main__":
    main()
