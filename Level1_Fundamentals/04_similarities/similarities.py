"""
MODULE 04 — Similarities
Concept: Measuring semantic distance between texts using multiple metrics.
Domain:  Finding analogous events across different historical eras.

Key questions this module answers:
  - Cosine vs Euclidean vs Dot-product similarity — when to use each?
  - Why does "fall of Rome" match "collapse of the Han Dynasty"?
  - What is semantic search vs keyword search?
  - How do similarity thresholds affect retrieval precision/recall?
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import json
import numpy as np
from dataclasses import dataclass
from backend.hybrid_client import client

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")

def _load(filename: str):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)


@dataclass
class Event:
    name: str
    year: str
    description: str
    vector: list[float] | None = None


def embed_events(events: list[Event]) -> list[Event]:
    print(f"Embedding {len(events)} historical events...")
    for i, ev in enumerate(events):
        result = client.embed(f"{ev.name} ({ev.year}): {ev.description}")
        ev.vector = result.vector
        print(f"  [{i+1}/{len(events)}] {ev.name}")
    return events


def cosine_similarity(a: list[float], b: list[float]) -> float:
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def euclidean_distance(a: list[float], b: list[float]) -> float:
    return float(np.linalg.norm(np.array(a) - np.array(b)))


def dot_product(a: list[float], b: list[float]) -> float:
    return float(np.dot(np.array(a), np.array(b)))


def semantic_search(query: str, events: list[Event], top_k: int = 5) -> list[tuple[Event, float]]:
    """Find the most semantically similar events to a free-text query."""
    query_result = client.embed(query)
    query_vec = query_result.vector

    scored = [(ev, cosine_similarity(query_vec, ev.vector)) for ev in events]
    return sorted(scored, key=lambda x: x[1], reverse=True)[:top_k]


def compare_similarity_metrics(event_a: Event, event_b: Event) -> dict:
    return {
        "cosine": cosine_similarity(event_a.vector, event_b.vector),
        "euclidean_distance": euclidean_distance(event_a.vector, event_b.vector),
        "dot_product": dot_product(event_a.vector, event_b.vector),
    }


def main():
    raw = _load("events.json")
    events = [Event(**item) for item in raw]
    events = embed_events(events)

    # --- Semantic search ---
    print("\n=== SEMANTIC SEARCH ===")
    queries = [
        "empire collapse due to invasion and internal weakness",
        "plague pandemic devastating a civilization",
        "revolution overthrowing colonial or monarchical rule",
    ]
    for query in queries:
        print(f"\nQuery: '{query}'")
        results = semantic_search(query, events, top_k=4)
        for ev, score in results:
            print(f"  {score:.3f}  [{ev.year}] {ev.name}")

    # --- Metric comparison ---
    print("\n=== METRIC COMPARISON ===")
    pairs = [
        ("Fall of Western Rome", "Collapse of Han Dynasty"),
        ("American Revolution", "French Revolution"),
        ("Black Death in Europe", "Antonine Plague in Rome"),
    ]
    event_map = {ev.name: ev for ev in events}
    for name_a, name_b in pairs:
        ev_a, ev_b = event_map[name_a], event_map[name_b]
        metrics = compare_similarity_metrics(ev_a, ev_b)
        print(f"\n  '{name_a}' vs '{name_b}'")
        for metric, value in metrics.items():
            print(f"    {metric:20s}: {value:.4f}")


if __name__ == "__main__":
    main()
