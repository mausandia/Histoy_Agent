"""
MODULE 06 — Trade-offs
Concept: Speed vs quality vs cost in model selection and inference settings.
Domain:  Compare model sizes and parameters on Universal History Q&A.

Key questions this module answers:
  - How does model size affect answer quality?
  - What is the latency vs quality curve?
  - How do temperature and top_p affect output diversity?
  - When is a 3B model good enough vs needing 8B or a cloud model?
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import time
import json
import statistics
from dataclasses import dataclass, asdict
from backend.hybrid_client import HybridClient

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")

def _load(filename: str):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)

_config = _load("benchmark_config.json")
HISTORY_QUESTIONS: list[str] = _config["questions"]
MODELS_TO_COMPARE: list[tuple[str, str]] = [(m["provider"], m["model"]) for m in _config["models"]]


@dataclass
class BenchmarkResult:
    question: str
    model: str
    provider: str
    latency_ms: float
    tokens: int
    tokens_per_second: float
    answer_preview: str
    answer_length: int


def benchmark_model(question: str, provider: str, model: str) -> BenchmarkResult:
    if provider == "ollama":
        c = HybridClient(local_model=model)
        result = c.generate(question, system="Answer concisely in 3-4 sentences.", max_tokens=300)
    else:
        c = HybridClient(cloud_model=model)
        result = c.generate(
            question, system="Answer concisely in 3-4 sentences.", max_tokens=300, force_cloud=True
        )

    tps = result.tokens_estimated / (result.latency_ms / 1000) if result.latency_ms > 0 else 0

    return BenchmarkResult(
        question=question,
        model=result.model,
        provider=result.provider,
        latency_ms=result.latency_ms,
        tokens=result.tokens_estimated,
        tokens_per_second=round(tps, 1),
        answer_preview=result.text[:200],
        answer_length=len(result.text),
    )


def run_benchmark(questions: list[str], models: list[tuple]) -> list[BenchmarkResult]:
    results = []
    for provider, model in models:
        print(f"\n--- Benchmarking: {model} ({provider}) ---")
        for q in questions:
            print(f"  Q: {q[:60]}...")
            try:
                r = benchmark_model(q, provider, model)
                results.append(r)
                print(f"  ✓ {r.latency_ms}ms | {r.tokens} tokens | {r.tokens_per_second} tok/s")
            except Exception as e:
                print(f"  ✗ SKIPPED: {e}")
    return results


def print_summary_table(results: list[BenchmarkResult]):
    from itertools import groupby
    print("\n=== BENCHMARK SUMMARY ===")
    print(f"{'Model':<35} {'Avg Latency':>12} {'Avg Tok/s':>10} {'Avg Length':>10}")
    print("-" * 70)

    by_model = {}
    for r in results:
        key = f"{r.model} ({r.provider})"
        by_model.setdefault(key, []).append(r)

    for model_key, group in sorted(by_model.items()):
        avg_latency = statistics.mean(r.latency_ms for r in group)
        avg_tps = statistics.mean(r.tokens_per_second for r in group)
        avg_len = statistics.mean(r.answer_length for r in group)
        print(f"{model_key:<35} {avg_latency:>11.0f}ms {avg_tps:>10.1f} {avg_len:>10.0f}")


def temperature_exploration():
    """Show how temperature affects output diversity."""
    import requests

    question = "What was the most important invention of the ancient world?"
    temps = [0.0, 0.5, 1.0, 1.5]

    print("\n=== TEMPERATURE EXPLORATION ===")
    print(f"Question: {question}\n")

    for temp in temps:
        payload = {
            "model": "llama3.2:3b",
            "prompt": question,
            "stream": False,
            "options": {"temperature": temp, "num_predict": 80},
        }
        t0 = time.perf_counter()
        try:
            r = requests.post("http://localhost:11434/api/generate", json=payload, timeout=60)
            r.raise_for_status()
            text = r.json()["response"]
            latency = (time.perf_counter() - t0) * 1000
            print(f"  [temp={temp}] ({latency:.0f}ms): {text[:150].strip()}")
        except Exception as e:
            print(f"  [temp={temp}] SKIPPED: {e}")


def main():
    results = run_benchmark(HISTORY_QUESTIONS[:2], MODELS_TO_COMPARE)
    print_summary_table(results)

    output_path = os.path.join(os.path.dirname(__file__), "benchmark_results.json")
    with open(output_path, "w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    print(f"\nFull results saved to: {output_path}")

    temperature_exploration()


if __name__ == "__main__":
    main()
