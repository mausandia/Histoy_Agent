"""
MODULE 4.04 — Parallel Workflows
Concept: Independent sub-tasks can run concurrently to reduce total latency.
         asyncio enables fan-out (parallel dispatch) and fan-in (aggregation).

Patterns:
  - Fan-out / fan-in:   dispatch N tasks in parallel, collect results
  - Pipeline:           stage A feeds stage B (sequential by design)
  - Scatter-gather:     fan-out with partial failure handling
  - Map-reduce async:   parallel map, sequential reduce
  - Task graph (DAG):   express dependencies; run independent nodes in parallel

Key questions:
  - When does parallelism hurt? (rate limits, shared state)
  - What is the difference between concurrency and parallelism in Python?
  - How do you handle partial failures in a parallel workflow?
"""

import sys, os, json, asyncio, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from dataclasses import dataclass, field
from typing import Any, Coroutine
from backend.hybrid_client import client

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")

def load_data(filename):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)

KB = load_data("knowledge_base.json")


# ── Async LLM wrapper ──────────────────────────────────────────────────────────

async def async_generate(prompt: str, system: str = "", max_tokens: int = 200,
                          label: str = "") -> dict:
    """
    Async wrapper around the synchronous hybrid client.
    Runs blocking I/O in a thread pool to avoid blocking the event loop.
    """
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(
        None,
        lambda: client.generate(prompt, system=system, max_tokens=max_tokens)
    )
    return {
        "label":      label,
        "text":       result.text,
        "latency_ms": result.latency_ms,
        "provider":   result.provider,
    }


# ── Pattern 1: Fan-out / Fan-in ────────────────────────────────────────────────

async def fan_out_research(civilizations: list[str]) -> dict:
    """
    Fan-out: launch one research task per civilization simultaneously.
    Fan-in: collect all results.
    """
    t0 = time.time()

    tasks = [
        async_generate(
            f"In 2 sentences, what was the most significant economic achievement of {civ}?",
            label=civ,
            max_tokens=100,
        )
        for civ in civilizations
    ]
    results = await asyncio.gather(*tasks)
    elapsed = int((time.time() - t0) * 1000)

    return {
        "pattern":    "fan_out_fan_in",
        "results":    results,
        "total_ms":   elapsed,
        "task_count": len(civilizations),
    }


# ── Pattern 2: Scatter-gather with partial failure ─────────────────────────────

async def scatter_gather(queries: list[str], timeout_s: float = 10.0) -> dict:
    """
    Launch queries in parallel; collect whatever finishes within timeout.
    Failed/timed-out tasks don't abort the whole batch.
    """
    t0 = time.time()

    async def safe_generate(prompt: str, label: str) -> dict:
        try:
            return await asyncio.wait_for(
                async_generate(prompt, label=label, max_tokens=100),
                timeout=timeout_s,
            )
        except asyncio.TimeoutError:
            return {"label": label, "text": "[TIMEOUT]", "latency_ms": -1, "provider": "none"}
        except Exception as e:
            return {"label": label, "text": f"[ERROR: {e}]", "latency_ms": -1, "provider": "none"}

    tasks   = [safe_generate(q, label=f"Q{i+1}") for i, q in enumerate(queries)]
    results = await asyncio.gather(*tasks)

    successes = [r for r in results if not r["text"].startswith("[")]
    return {
        "pattern":     "scatter_gather",
        "results":     results,
        "succeeded":   len(successes),
        "failed":      len(results) - len(successes),
        "total_ms":    int((time.time() - t0) * 1000),
    }


# ── Pattern 3: Async map-reduce ────────────────────────────────────────────────

async def async_map_reduce(text: str, question: str,
                            chunk_size: int = 150) -> dict:
    """
    Map: summarize chunks in parallel.
    Reduce: combine summaries sequentially (must happen after all maps complete).
    """
    words  = text.split()
    chunks = [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]
    t0     = time.time()

    # Map phase — parallel
    map_tasks = [
        async_generate(
            f"Summarize in 1 sentence (chunk {i+1}/{len(chunks)}):\n{chunk}",
            label=f"chunk_{i+1}",
            max_tokens=60,
        )
        for i, chunk in enumerate(chunks)
    ]
    summaries = await asyncio.gather(*map_tasks)

    # Reduce phase — sequential (depends on all map results)
    combined = "\n".join(f"[{s['label']}]: {s['text']}" for s in summaries)
    final    = await async_generate(
        f"{len(summaries)} chunk summaries. Answer: {question}\n\n{combined}",
        label="reduce",
        max_tokens=200,
    )

    return {
        "pattern":    "async_map_reduce",
        "chunks":     len(chunks),
        "question":   question,
        "answer":     final["text"],
        "total_ms":   int((time.time() - t0) * 1000),
        "map_calls":  len(chunks),
        "total_calls": len(chunks) + 1,
    }


# ── Pattern 4: Task DAG ─────────────────────────────────────────────────────────

@dataclass
class Task:
    name:     str
    prompt:   str
    deps:     list[str] = field(default_factory=list)  # names of tasks that must finish first
    result:   str       = ""
    done:     bool      = False

class TaskDAG:
    """
    Simple DAG executor: run tasks whose dependencies are satisfied.
    Independent tasks execute concurrently.
    """

    def __init__(self, tasks: list[Task]):
        self.tasks = {t.name: t for t in tasks}

    def _ready(self) -> list[Task]:
        return [
            t for t in self.tasks.values()
            if not t.done and all(self.tasks[d].done for d in t.deps)
        ]

    async def run(self, verbose: bool = True) -> dict[str, str]:
        t0 = time.time()
        while any(not t.done for t in self.tasks.values()):
            ready = self._ready()
            if not ready:
                break

            if verbose:
                print(f"  [DAG] Running in parallel: {[t.name for t in ready]}")

            async def execute(task: Task):
                # Inject dependency results into prompt
                dep_context = "\n".join(
                    f"[{d}]: {self.tasks[d].result[:150]}" for d in task.deps
                )
                prompt = f"{task.prompt}\n\n{dep_context}" if dep_context else task.prompt
                r = await async_generate(prompt, label=task.name, max_tokens=200)
                task.result = r["text"]
                task.done   = True
                if verbose:
                    print(f"    ✓ {task.name} ({r['latency_ms']}ms)")

            await asyncio.gather(*[execute(t) for t in ready])

        return {name: t.result for name, t in self.tasks.items()}, int((time.time() - t0) * 1000)


# ── Timing comparison: parallel vs sequential ──────────────────────────────────

async def compare_parallel_vs_sequential(prompts: list[str]) -> dict:
    """Run the same prompts both ways and compare elapsed time."""
    # Sequential
    t0 = time.time()
    seq_results = []
    for p in prompts:
        r = await async_generate(p, max_tokens=80)
        seq_results.append(r)
    seq_ms = int((time.time() - t0) * 1000)

    # Parallel
    t0       = time.time()
    par_results = await asyncio.gather(*[async_generate(p, max_tokens=80) for p in prompts])
    par_ms   = int((time.time() - t0) * 1000)

    speedup  = round(seq_ms / max(par_ms, 1), 2)
    return {
        "n_tasks":       len(prompts),
        "sequential_ms": seq_ms,
        "parallel_ms":   par_ms,
        "speedup":       speedup,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

async def async_main():
    print(f"Provider: {client.status()['active_provider']}\n")

    # 1. Fan-out / fan-in
    civs = ["Roman Empire", "Han Dynasty", "Islamic Caliphate", "Byzantine Empire"]
    print("=== 1. FAN-OUT / FAN-IN ===")
    r = await fan_out_research(civs)
    print(f"Launched {r['task_count']} tasks in parallel | {r['total_ms']}ms total")
    for res in r["results"]:
        print(f"  [{res['label']}] {res['text'][:80]}...")

    # 2. Scatter-gather
    print("\n=== 2. SCATTER-GATHER ===")
    queries = [
        "What year did Rome fall?",
        "Who was Genghis Khan?",
        "When was the Battle of Hastings?",
    ]
    r = await scatter_gather(queries)
    print(f"Succeeded: {r['succeeded']}/{len(queries)} | {r['total_ms']}ms")
    for res in r["results"]:
        print(f"  [{res['label']}] {res['text'][:60]}...")

    # 3. Async map-reduce
    print("\n=== 3. ASYNC MAP-REDUCE ===")
    long_text = " ".join(e["text"] for e in KB)
    question  = "What patterns of collapse appear across multiple civilizations?"
    r = await async_map_reduce(long_text, question, chunk_size=100)
    print(f"Chunks: {r['chunks']} | Calls: {r['total_calls']} | {r['total_ms']}ms")
    print(f"Answer: {r['answer'][:200]}...")

    # 4. Task DAG
    print("\n=== 4. TASK DAG ===")
    dag = TaskDAG([
        Task("search_rome",   "In 2 sentences: causes of Rome's fall",          deps=[]),
        Task("search_han",    "In 2 sentences: causes of Han Dynasty collapse",  deps=[]),
        Task("compare",       "Compare the two collapses. Key similarities?",    deps=["search_rome", "search_han"]),
        Task("lessons",       "What can modern states learn from these collapses?", deps=["compare"]),
    ])
    results, elapsed = await dag.run()
    print(f"Total DAG time: {elapsed}ms")
    print(f"Final lesson: {results['lessons'][:200]}...")

    # 5. Timing comparison
    print("\n=== 5. PARALLEL vs SEQUENTIAL ===")
    prompts = [
        "One sentence on the Silk Road:",
        "One sentence on the Black Death:",
        "One sentence on the Mongol Empire:",
        "One sentence on Byzantine decline:",
    ]
    timing = await compare_parallel_vs_sequential(prompts)
    print(f"Sequential: {timing['sequential_ms']}ms")
    print(f"Parallel  : {timing['parallel_ms']}ms")
    print(f"Speedup   : {timing['speedup']}×")


def main():
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
