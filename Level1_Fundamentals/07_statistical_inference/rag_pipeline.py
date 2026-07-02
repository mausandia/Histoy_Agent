"""
MODULE 07 — Statistical Inference & RAG
Concept: Retrieval-Augmented Generation — combining retrieval stats with LLM generation.
Domain:  Q&A over a Universal History knowledge base with measurable retrieval metrics.

Key questions this module answers:
  - What is RAG and why does it outperform pure LLM generation for factual queries?
  - How do precision, recall, and MRR measure retrieval quality?
  - What is the difference between a parametric (model weights) and non-parametric (retrieval) knowledge?
  - How does chunk size affect retrieval precision?
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import json
import numpy as np
from dataclasses import dataclass, field
from backend.hybrid_client import client

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")

def _load(filename: str):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)

KNOWLEDGE_BASE: list[dict] = _load("knowledge_base.json")
TEST_QUESTIONS: list[dict] = _load("test_questions.json")


# ── Embedding & retrieval ─────────────────────────────────────────────────────

@dataclass
class KBEntry:
    id: str
    title: str
    text: str
    tags: list[str]
    vector: list[float] = field(default_factory=list)


def build_index(kb: list[dict]) -> list[KBEntry]:
    entries = [KBEntry(**item) for item in kb]
    print(f"Building index for {len(entries)} knowledge base entries...")
    for entry in entries:
        result = client.embed(f"{entry.title}: {entry.text}")
        entry.vector = result.vector
        print(f"  ✓ [{entry.id}] {entry.title}")
    return entries


def retrieve(query: str, index: list[KBEntry], top_k: int = 3) -> list[tuple[KBEntry, float]]:
    q_result = client.embed(query)
    q_vec = np.array(q_result.vector)

    scored = []
    for entry in index:
        ev = np.array(entry.vector)
        score = float(np.dot(q_vec, ev) / (np.linalg.norm(q_vec) * np.linalg.norm(ev)))
        scored.append((entry, score))

    return sorted(scored, key=lambda x: x[1], reverse=True)[:top_k]


def generate_answer(question: str, retrieved: list[tuple[KBEntry, float]]) -> str:
    context = "\n\n".join(
        [f"[Source: {e.title}]\n{e.text}" for e, _ in retrieved]
    )
    prompt = (
        f"Using only the following historical sources, answer the question accurately.\n\n"
        f"SOURCES:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        f"ANSWER (cite your sources by title):"
    )
    result = client.generate(prompt, max_tokens=400)
    return result.text


# ── Retrieval metrics ─────────────────────────────────────────────────────────

def precision_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    retrieved_k = retrieved_ids[:k]
    hits = sum(1 for r_id in retrieved_k if r_id in relevant_ids)
    return hits / k


def recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    retrieved_k = retrieved_ids[:k]
    hits = sum(1 for r_id in retrieved_k if r_id in relevant_ids)
    return hits / len(relevant_ids)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
    for i, r_id in enumerate(retrieved_ids):
        if r_id in relevant_ids:
            return 1.0 / (i + 1)
    return 0.0


def evaluate_retrieval(index: list[KBEntry], test_qs: list[dict], top_k: int = 3) -> dict:
    p_scores, r_scores, rr_scores = [], [], []

    print(f"\n=== RETRIEVAL EVALUATION (k={top_k}) ===")
    for item in test_qs:
        question = item["question"]
        relevant_ids = item["relevant_ids"]
        retrieved = retrieve(question, index, top_k=top_k)
        retrieved_ids = [e.id for e, _ in retrieved]

        p = precision_at_k(retrieved_ids, relevant_ids, top_k)
        r = recall_at_k(retrieved_ids, relevant_ids, top_k)
        rr = reciprocal_rank(retrieved_ids, relevant_ids)
        p_scores.append(p)
        r_scores.append(r)
        rr_scores.append(rr)

        print(f"\n  Q: {question}")
        print(f"  Retrieved: {retrieved_ids} | Relevant: {relevant_ids}")
        print(f"  P@{top_k}={p:.2f}  R@{top_k}={r:.2f}  RR={rr:.2f}")

    return {
        f"MAP@{top_k}": sum(p_scores) / len(p_scores),
        f"MAR@{top_k}": sum(r_scores) / len(r_scores),
        "MRR": sum(rr_scores) / len(rr_scores),
    }


def main():
    print(f"Client: {client.status()['active_provider']}")
    index = build_index(KNOWLEDGE_BASE)

    # RAG Q&A demo
    print("\n=== RAG Q&A DEMO ===")
    for item in TEST_QUESTIONS[:2]:
        question = item["question"]
        print(f"\nQ: {question}")
        retrieved = retrieve(question, index, top_k=3)
        print("Retrieved chunks:")
        for entry, score in retrieved:
            print(f"  {score:.3f}  [{entry.id}] {entry.title}")
        answer = generate_answer(question, retrieved)
        print(f"\nA: {answer[:400]}")

    # Retrieval metrics
    metrics = evaluate_retrieval(index, TEST_QUESTIONS, top_k=3)
    print("\n=== AGGREGATE METRICS ===")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.3f}")


if __name__ == "__main__":
    main()
