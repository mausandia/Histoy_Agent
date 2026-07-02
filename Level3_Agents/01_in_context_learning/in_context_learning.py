"""
MODULE 3.01 — In-Context Learning (ICL)
Concept: The model learns from examples placed in its context window — no weight updates.
         Dynamic ICL selects the most relevant examples per query using embeddings.

Key questions:
  - What is the difference between ICL and fine-tuning?
  - Why do semantically relevant examples outperform random examples?
  - What is the optimal k (number of examples)?
  - What makes a good ICL example?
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

EXAMPLES = load_data("icl_examples.json")
KB        = load_data("knowledge_base.json")


# ── Example pool with cached embeddings ──────────────────────────────────────

@dataclass
class Example:
    question:  str
    answer:    str
    reasoning: str
    category:  str
    region:    str
    era:       str
    vector:    list[float] | None = None

    def to_shot(self) -> str:
        return f"Q: {self.question}\nReasoning: {self.reasoning}\nA: {self.answer}"


def build_example_pool(examples: list[dict]) -> list[Example]:
    pool = [Example(**e) for e in examples]
    print(f"Embedding {len(pool)} examples into the ICL pool...")
    for ex in pool:
        ex.vector = client.embed(ex.question).vector
    return pool


def cosine(a, b) -> float:
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


# ── Dynamic vs static selection ───────────────────────────────────────────────

def select_dynamic(query: str, pool: list[Example], k: int = 3) -> list[Example]:
    """Select k most semantically similar examples to the query."""
    q_vec  = client.embed(query).vector
    scored = sorted(pool, key=lambda e: cosine(q_vec, e.vector), reverse=True)
    return scored[:k]


def select_random(pool: list[Example], k: int = 3) -> list[Example]:
    """Baseline: select k random examples (ignores query relevance)."""
    import random
    return random.sample(pool, min(k, len(pool)))


def select_by_category(query: str, pool: list[Example], k: int = 3) -> list[Example]:
    """Keyword-based selection — simulates naive metadata filtering."""
    keywords = {
        "collapse": ["fall", "collapse", "end", "decline", "fragmented"],
        "revolution": ["revolution", "revolt", "uprising", "overthrow"],
        "trade": ["trade", "silk road", "commerce", "merchant"],
        "pandemic": ["plague", "disease", "epidemic", "pandemic"],
        "technology": ["invention", "printing", "industrial", "technology"],
    }
    q_lower = query.lower()
    for category, words in keywords.items():
        if any(w in q_lower for w in words):
            matches = [e for e in pool if e.category == category]
            if matches:
                return matches[:k]
    return pool[:k]


# ── Prompt builders ───────────────────────────────────────────────────────────

def build_icl_prompt(query: str, examples: list[Example], system_suffix: str = "") -> tuple[str, str]:
    shots = "\n\n".join(ex.to_shot() for ex in examples)
    system = (
        "You are a knowledgeable historian. "
        "Study the examples below carefully, then answer the new question using the same reasoning style."
        + (f"\n{system_suffix}" if system_suffix else "")
    )
    prompt = f"Examples:\n{shots}\n\nNow answer:\nQ: {query}\nReasoning:"
    return system, prompt


def generate_with_icl(query: str, examples: list[Example]) -> dict:
    system, prompt = build_icl_prompt(query, examples)
    result = client.generate(prompt, system=system, max_tokens=400)
    text   = result.text
    parts  = text.split("\nA:")
    return {
        "query":     query,
        "reasoning": parts[0].strip() if len(parts) > 1 else text[:200],
        "answer":    parts[1].strip() if len(parts) > 1 else text,
        "provider":  result.provider,
        "model":     result.model,
        "latency_ms": result.latency_ms,
        "n_examples": len(examples),
        "example_questions": [e.question[:50] for e in examples],
    }


# ── k sensitivity analysis ────────────────────────────────────────────────────

def k_sensitivity(query: str, pool: list[Example], k_values: list[int] = [0, 1, 2, 3, 5]) -> list[dict]:
    """Run the same query with different numbers of dynamic examples."""
    results = []
    for k in k_values:
        if k == 0:
            result = client.generate(
                f"Q: {query}\nA:",
                system="You are a knowledgeable historian.",
                max_tokens=200,
            )
            results.append({"k": 0, "answer": result.text.strip()[:200], "latency_ms": result.latency_ms})
        else:
            examples = select_dynamic(query, pool, k=k)
            r = generate_with_icl(query, examples)
            results.append({"k": k, "answer": r["answer"][:200], "latency_ms": r["latency_ms"]})
        print(f"  k={k}: {results[-1]['answer'][:80].strip()}...")
    return results


# ── Coverage analysis ─────────────────────────────────────────────────────────

def analyse_pool_coverage(pool: list[Example]):
    """Show distribution of the example pool by category, region, era."""
    from collections import Counter
    cats    = Counter(e.category for e in pool)
    regions = Counter(e.region for e in pool)
    eras    = Counter(e.era for e in pool)

    print(f"Pool size: {len(pool)} examples")
    print(f"Categories : {dict(cats)}")
    print(f"Regions    : {dict(regions)}")
    print(f"Eras       : {dict(eras)}")


# ── Main ──────────────────────────────────────────────────────────────────────

EVAL_QUERIES = [
    ("Why did the Byzantine Empire survive 1000 years after Rome fell?",         "collapse"),
    ("How did the Mongol invasion affect the Islamic world?",                     "conflict"),
    ("What role did disease play in the Spanish conquest of the Americas?",       "pandemic"),
    ("How did geography influence the rise of the Greek city-states?",            "geography"),
]

def main():
    print(f"Provider: {client.status()['active_provider']}\n")
    pool = build_example_pool(EXAMPLES)

    print("\n=== POOL COVERAGE ===")
    analyse_pool_coverage(pool)

    print("\n=== DYNAMIC vs RANDOM vs KEYWORD SELECTION ===")
    query = "Why did the Mongol Empire fragment after Genghis Khan's death?"
    print(f"Query: {query}\n")

    dynamic_ex  = select_dynamic(query, pool, k=3)
    random_ex   = select_random(pool, k=3)
    keyword_ex  = select_by_category(query, pool, k=3)

    print("Dynamic  (semantic):", [e.question[:45] for e in dynamic_ex])
    print("Random   (baseline):", [e.question[:45] for e in random_ex])
    print("Keyword  (metadata):", [e.question[:45] for e in keyword_ex])

    print("\nDynamic answer:")
    r_dynamic = generate_with_icl(query, dynamic_ex)
    print(f"  [{r_dynamic['provider']} {r_dynamic['latency_ms']}ms] {r_dynamic['answer'][:200]}")

    print("\nRandom answer:")
    r_random = generate_with_icl(query, random_ex)
    print(f"  [{r_random['provider']} {r_random['latency_ms']}ms] {r_random['answer'][:200]}")

    print("\n=== k SENSITIVITY ===")
    query = "What caused the collapse of Bronze Age civilizations?"
    print(f"Query: {query}")
    k_sensitivity(query, pool, k_values=[0, 1, 3, 5])

    print("\n=== CROSS-DOMAIN TRANSFER ===")
    for query, expected_cat in EVAL_QUERIES:
        examples = select_dynamic(query, pool, k=2)
        selected_cats = [e.category for e in examples]
        print(f"\nQ: {query[:60]}")
        print(f"  Expected category: {expected_cat}  |  Selected: {selected_cats}")


if __name__ == "__main__":
    main()
