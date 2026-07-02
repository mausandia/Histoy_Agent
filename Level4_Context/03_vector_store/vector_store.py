"""
MODULE 4.03 — Persistent Vector Store (ChromaDB)
Concept: Level 3 semantic memory reset on restart. A vector database persists
         embeddings across sessions — enabling long-lived associative recall.

ChromaDB concepts:
  - Collection:   named group of documents + their embeddings
  - Document:     text + metadata + embedding stored together
  - Query:        embed query → nearest-neighbor search over stored vectors
  - Metadata:     filter results by era, region, topic before vector search

Patterns:
  - Dense retrieval:  vector similarity only
  - Metadata filter:  restrict candidate set before similarity ranking
  - Hybrid search:    BM25 keyword + vector similarity combined

Key questions:
  - What is the difference between ChromaDB and SQLite for storage?
  - Why does pre-filtering by metadata improve retrieval precision?
  - When does keyword search outperform vector search?
"""

import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from dataclasses import dataclass
from backend.hybrid_client import client

DATA_DIR   = os.path.join(os.path.dirname(__file__), "../../data")
CHROMA_DIR = os.path.join(DATA_DIR, "chroma_db")

def load_data(filename):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)

KB = load_data("knowledge_base.json")


# ── ChromaDB setup ─────────────────────────────────────────────────────────────

def get_chroma_client():
    try:
        import chromadb
        return chromadb.PersistentClient(path=CHROMA_DIR)
    except ImportError:
        raise ImportError("chromadb not installed. Run: pip install chromadb")


# ── Collection management ──────────────────────────────────────────────────────

class HistoryVectorStore:
    """Persistent vector store for historical knowledge base entries."""

    COLLECTION = "history_kb"

    def __init__(self):
        chroma       = get_chroma_client()
        self.col     = chroma.get_or_create_collection(
            name=self.COLLECTION,
            metadata={"hnsw:space": "cosine"}
        )

    def add_documents(self, entries: list[dict]) -> int:
        """Add KB entries to the collection. Returns count added."""
        existing_ids = set(self.col.get()["ids"])

        docs, metas, ids, embeddings = [], [], [], []
        for e in entries:
            if e["id"] in existing_ids:
                continue
            text = f"{e['title']}: {e['text']}"
            vec  = client.embed(text).vector
            docs.append(text)
            embeddings.append(vec)
            metas.append({
                "id":    e["id"],
                "title": e["title"],
                "tags":  ",".join(e.get("tags", [])),
            })
            ids.append(e["id"])

        if ids:
            self.col.add(documents=docs, embeddings=embeddings, metadatas=metas, ids=ids)
        return len(ids)

    def query(self, query: str, top_k: int = 3,
              filter_tags: list[str] | None = None) -> list[dict]:
        """
        Dense retrieval: embed query → nearest neighbors.
        Optional metadata pre-filter by tags.
        """
        q_vec  = client.embed(query).vector
        where  = {"tags": {"$contains": filter_tags[0]}} if filter_tags else None
        kwargs = dict(query_embeddings=[q_vec], n_results=min(top_k, self.col.count()))
        if where:
            kwargs["where"] = where

        results = self.col.query(**kwargs)
        hits = []
        for i, doc in enumerate(results["documents"][0]):
            hits.append({
                "text":     doc,
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            })
        return hits

    def keyword_search(self, keyword: str, top_k: int = 3) -> list[dict]:
        """BM25-style keyword search using ChromaDB's where_document filter."""
        results = self.col.query(
            query_texts=[keyword],
            n_results=min(top_k, self.col.count()),
            where_document={"$contains": keyword},
        )
        hits = []
        for i, doc in enumerate(results["documents"][0]):
            hits.append({
                "text":     doc,
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            })
        return hits

    def hybrid_search(self, query: str, keyword: str = "",
                      top_k: int = 3, alpha: float = 0.7) -> list[dict]:
        """
        Hybrid: combine dense vector score (alpha) + keyword match bonus (1-alpha).
        alpha=1.0 → pure vector, alpha=0.0 → pure keyword.
        """
        dense   = {h["metadata"]["id"]: h for h in self.query(query, top_k=top_k * 2)}
        keyword_hits = {h["metadata"]["id"]: h for h in self.keyword_search(keyword or query, top_k=top_k * 2)} if keyword else {}

        all_ids = set(dense) | set(keyword_hits)
        scored  = []
        for doc_id in all_ids:
            d_score = 1.0 - dense.get(doc_id, {}).get("distance", 1.0)   # cosine: lower distance = higher score
            k_score = 1.0 if doc_id in keyword_hits else 0.0
            combined = alpha * d_score + (1 - alpha) * k_score
            entry    = dense.get(doc_id) or keyword_hits[doc_id]
            scored.append((combined, entry))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [entry for _, entry in scored[:top_k]]

    def count(self) -> int:
        return self.col.count()

    def delete_collection(self):
        chroma = get_chroma_client()
        chroma.delete_collection(self.COLLECTION)


# ── Session memory store ───────────────────────────────────────────────────────

class SessionMemoryStore:
    """
    Persistent semantic memory for agent conversations.
    Unlike Level 3 SemanticMemory, this survives restarts.
    """

    def __init__(self, session_id: str):
        chroma          = get_chroma_client()
        self.session_id = session_id
        self.col        = chroma.get_or_create_collection(
            name=f"session_{session_id}",
            metadata={"hnsw:space": "cosine"}
        )
        self._counter   = self.col.count()

    def remember(self, content: str, topic: str = "", role: str = "agent"):
        vec = client.embed(content).vector
        self.col.add(
            documents=[content],
            embeddings=[vec],
            metadatas=[{"topic": topic, "role": role}],
            ids=[f"mem_{self._counter}"],
        )
        self._counter += 1

    def recall(self, query: str, top_k: int = 3) -> list[dict]:
        if self.col.count() == 0:
            return []
        q_vec   = client.embed(query).vector
        results = self.col.query(query_embeddings=[q_vec], n_results=min(top_k, self.col.count()))
        return [
            {"text": d, "meta": m, "distance": dist}
            for d, m, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]

    def count(self) -> int:
        return self.col.count()


# ── RAG pipeline using ChromaDB ────────────────────────────────────────────────

def rag_answer(question: str, store: HistoryVectorStore,
               use_hybrid: bool = False) -> dict:
    """Retrieval-augmented generation using the persistent vector store."""
    if use_hybrid:
        keyword = question.split()[0]
        docs    = store.hybrid_search(question, keyword=keyword, top_k=3)
    else:
        docs    = store.query(question, top_k=3)

    context = "\n\n".join(
        f"[Source: {h['metadata'].get('title', '?')}]\n{h['text'][:300]}"
        for h in docs
    )
    prompt = (
        f"Answer this question using ONLY the provided sources:\n"
        f"Question: {question}\n\nSOURCES:\n{context}"
    )
    result = client.generate(prompt, max_tokens=300)
    return {
        "question":  question,
        "answer":    result.text,
        "sources":   [h["metadata"].get("title", "?") for h in docs],
        "retrieval": "hybrid" if use_hybrid else "dense",
    }


# ── Main ──────────────────────────────────────────────────────────────────────

TEST_QUERIES = [
    ("What caused the fall of the Roman Empire?",              ["rome"]),
    ("How did trade shape early civilizations?",               ["trade"]),
    ("What was the impact of the Mongol invasions?",           ["mongols"]),
    ("How did disease affect historical population dynamics?", ["plague"]),
]

def main():
    print(f"Provider: {client.status()['active_provider']}\n")

    # 1. Initialize and populate store
    print("=== 1. POPULATING VECTOR STORE ===")
    store = HistoryVectorStore()
    added = store.add_documents(KB)
    print(f"Added {added} new documents | Total: {store.count()}")

    # 2. Dense retrieval
    print("\n=== 2. DENSE RETRIEVAL ===")
    for query, _ in TEST_QUERIES[:2]:
        hits = store.query(query, top_k=2)
        print(f"\nQ: {query[:60]}")
        for h in hits:
            print(f"  [{h['distance']:.3f}] {h['metadata']['title']}")

    # 3. Metadata-filtered retrieval
    print("\n=== 3. FILTERED RETRIEVAL ===")
    hits = store.query("military campaigns and conquest", top_k=3, filter_tags=["warfare"])
    print(f"Filter: tags contains 'warfare'")
    for h in hits:
        print(f"  {h['metadata']['title']} — tags: {h['metadata']['tags']}")

    # 4. Hybrid search
    print("\n=== 4. HYBRID SEARCH ===")
    q = "Mongol empire trade routes"
    dense  = store.query(q, top_k=3)
    hybrid = store.hybrid_search(q, keyword="Mongol", top_k=3)
    print(f"Dense  results: {[h['metadata']['title'] for h in dense]}")
    print(f"Hybrid results: {[h['metadata']['title'] for h in hybrid]}")

    # 5. RAG pipeline
    print("\n=== 5. RAG ANSWERS ===")
    for query, _ in TEST_QUERIES[:2]:
        result = rag_answer(query, store, use_hybrid=True)
        print(f"\nQ: {query[:60]}")
        print(f"  Sources: {result['sources']}")
        print(f"  Answer: {result['answer'][:150]}...")

    # 6. Persistent session memory
    print("\n=== 6. PERSISTENT SESSION MEMORY ===")
    mem = SessionMemoryStore(session_id="demo_001")
    mem.remember("We discussed the Mongol invasions and their trade impact", topic="mongols")
    mem.remember("The Black Death arrived in Europe in 1347 via trade routes", topic="plague")
    recalled = mem.recall("disease along trade routes", top_k=2)
    for r in recalled:
        print(f"  [{r['distance']:.3f}] {r['text'][:80]}")
    print(f"  Session memory size: {mem.count()} entries")


if __name__ == "__main__":
    main()
