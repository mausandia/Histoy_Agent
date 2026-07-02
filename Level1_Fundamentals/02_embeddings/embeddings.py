"""
MODULE 02 — Embeddings
Concept: Dense vector representations that capture semantic meaning.
Domain:  Civilizations and historical events clustered by similarity.

Key questions this module answers:
  - What is a vector embedding?
  - Why do "Roman Empire" and "Han Dynasty" cluster together?
  - How does dimensionality affect meaning?
  - What is cosine similarity between embeddings?
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from backend.hybrid_client import client

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")

def _load(filename: str):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)

CIVILIZATIONS: dict[str, str] = _load("civilizations.json")


def embed_all_entities() -> tuple[list[str], list[list[float]]]:
    """Embed every historical entity using the hybrid client."""
    names = list(CIVILIZATIONS.keys())
    descriptions = list(CIVILIZATIONS.values())

    print(f"Embedding {len(names)} historical entities...")
    status = client.status()
    print(f"Provider: {status['active_provider']} ({status['ollama']['model'] if status['active_provider'] == 'ollama' else status['anthropic']['model']})")

    vectors = []
    for i, desc in enumerate(descriptions):
        result = client.embed(desc)
        vectors.append(result.vector)
        print(f"  [{i+1}/{len(descriptions)}] {names[i]} — {result.dimensions}d in {result.latency_ms}ms")

    return names, vectors


def cosine_similarity(a: list[float], b: list[float]) -> float:
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def top_similar(query_name: str, names: list[str], vectors: list[list[float]], top_k: int = 5) -> list[tuple[str, float]]:
    """Find the most similar entities to a given one."""
    idx = names.index(query_name)
    query_vec = vectors[idx]
    scores = [(names[i], cosine_similarity(query_vec, vectors[i])) for i in range(len(names)) if i != idx]
    return sorted(scores, key=lambda x: x[1], reverse=True)[:top_k]


def visualize_clusters(names: list[str], vectors: list[list[float]], method: str = "pca"):
    """2D visualization of embedding clusters."""
    matrix = np.array(vectors)

    if method == "pca":
        reducer = PCA(n_components=2)
        coords = reducer.fit_transform(matrix)
        title = "PCA — Historical Entity Embeddings"
    else:
        reducer = TSNE(n_components=2, perplexity=min(5, len(names) - 1), random_state=42)
        coords = reducer.fit_transform(matrix)
        title = "t-SNE — Historical Entity Embeddings"

    plt.figure(figsize=(14, 10))
    plt.scatter(coords[:, 0], coords[:, 1], s=80, alpha=0.7)
    for i, name in enumerate(names):
        plt.annotate(name, (coords[i, 0], coords[i, 1]), fontsize=8, alpha=0.9)
    plt.title(title)
    plt.tight_layout()
    output_path = os.path.join(os.path.dirname(__file__), f"clusters_{method}.png")
    plt.savefig(output_path, dpi=150)
    print(f"Saved: {output_path}")
    plt.show()


def main():
    names, vectors = embed_all_entities()

    # Similarity analysis
    print("\n=== SIMILARITY ANALYSIS ===")
    for query in ["Roman Empire (27 BCE)", "World War I (1914 CE)", "Islamic Caliphate (632 CE)"]:
        print(f"\nMost similar to '{query}':")
        for similar_name, score in top_similar(query, names, vectors):
            print(f"  {score:.3f}  {similar_name}")

    # Visualize
    print("\n=== GENERATING CLUSTER VISUALIZATION ===")
    visualize_clusters(names, vectors, method="pca")


if __name__ == "__main__":
    main()
