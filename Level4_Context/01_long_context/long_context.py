"""
MODULE 4.01 — Long Context Management
Concept: LLMs have a finite context window. Long documents require special
         strategies to fit, compress, or process in stages.

Strategies covered:
  - Truncation:             naive baseline — just cut the text
  - Map-reduce:             chunk → summarize each → combine summaries
  - Hierarchical:           map-reduce applied recursively until it fits
  - Context compression:    ask the LLM to compress while preserving key info
  - Sliding window:         overlap chunks for continuity

Key questions:
  - Why does map-reduce lose information that sliding window preserves?
  - When is hierarchical summarization worth the extra LLM calls?
  - What is the trade-off between chunk size and summary quality?
"""

import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from dataclasses import dataclass, field
from backend.hybrid_client import client

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")

def load_data(filename):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)

KB = load_data("knowledge_base.json")


# ── Utilities ──────────────────────────────────────────────────────────────────

def word_count(text: str) -> int:
    return len(text.split())

def build_long_document() -> str:
    """Concatenate all KB entries into a single long document for testing."""
    return "\n\n".join(
        f"=== {e['title']} ===\n{e['text']}" for e in KB
    )


# ── Strategy 1: Truncation (naive baseline) ────────────────────────────────────

def truncate_and_summarize(text: str, max_words: int = 600, question: str = "") -> dict:
    """Baseline: chop at max_words and hope for the best."""
    words  = text.split()
    chunk  = " ".join(words[:max_words])
    prompt = (
        f"Summarize the following historical text in 3 sentences:\n\n{chunk}"
        if not question else
        f"Based on the following text, answer: {question}\n\nText:\n{chunk}"
    )
    result = client.generate(prompt, max_tokens=200)
    return {
        "strategy":    "truncation",
        "input_words": word_count(text),
        "used_words":  min(max_words, word_count(text)),
        "coverage_pct": round(min(max_words, word_count(text)) / word_count(text) * 100, 1),
        "output":      result.text,
        "latency_ms":  result.latency_ms,
        "llm_calls":   1,
    }


# ── Strategy 2: Map-reduce ─────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 200, overlap: int = 20) -> list[str]:
    """Split text into overlapping word-level chunks."""
    words  = text.split()
    chunks = []
    start  = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap
    return chunks

def map_reduce_summarize(text: str, question: str = "", chunk_size: int = 200) -> dict:
    """
    Map: summarize each chunk independently.
    Reduce: combine chunk summaries into a final answer.
    """
    chunks   = chunk_text(text, chunk_size=chunk_size)
    calls    = 0

    # Map phase
    chunk_summaries = []
    for i, chunk in enumerate(chunks):
        prompt = (
            f"Summarize this historical excerpt in 2 sentences (chunk {i+1}/{len(chunks)}):\n\n{chunk}"
        )
        result = client.generate(prompt, max_tokens=120)
        chunk_summaries.append(result.text.strip())
        calls += 1

    # Reduce phase
    combined = "\n".join(f"[{i+1}] {s}" for i, s in enumerate(chunk_summaries))
    reduce_prompt = (
        f"You have {len(chunk_summaries)} summaries of a historical document.\n"
        f"{'Answer: ' + question if question else 'Synthesize them into one 3-sentence summary:'}\n\n"
        f"{combined}"
    )
    final = client.generate(reduce_prompt, max_tokens=300)
    calls += 1

    return {
        "strategy":    "map_reduce",
        "input_words": word_count(text),
        "chunks":      len(chunks),
        "output":      final.text,
        "latency_ms":  final.latency_ms,
        "llm_calls":   calls,
    }


# ── Strategy 3: Hierarchical summarization ─────────────────────────────────────

def hierarchical_summarize(text: str, question: str = "",
                            chunk_size: int = 200, target_chunks: int = 1) -> dict:
    """
    Recursively apply map-reduce until the combined summaries fit in one call.
    Level 1: N chunks → N summaries
    Level 2: N summaries → ceil(N/k) grouped summaries
    Level 3: final reduce
    """
    chunks = chunk_text(text, chunk_size=chunk_size)
    calls  = 0
    level  = 0
    current_texts = chunks

    while len(current_texts) > target_chunks:
        level += 1
        next_texts = []
        for chunk in current_texts:
            prompt = f"Summarize in 2 sentences (level {level} compression):\n\n{chunk}"
            result = client.generate(prompt, max_tokens=100)
            next_texts.append(result.text.strip())
            calls += 1
        current_texts = next_texts
        print(f"  [Hierarchical L{level}] {len(chunks) if level == 1 else len(current_texts)} → {len(next_texts)} chunks")

    final_prompt = (
        f"{'Answer: ' + question if question else 'Final synthesis in 3 sentences:'}\n\n"
        + "\n".join(current_texts)
    )
    result = client.generate(final_prompt, max_tokens=300)
    calls += 1

    return {
        "strategy":    "hierarchical",
        "input_words": word_count(text),
        "levels":      level,
        "output":      result.text,
        "latency_ms":  result.latency_ms,
        "llm_calls":   calls,
    }


# ── Strategy 4: Context compression ────────────────────────────────────────────

def compress_context(text: str, target_words: int = 300, question: str = "") -> dict:
    """
    Ask the LLM to compress the text while preserving information relevant to a question.
    More intelligent than truncation; preserves key entities and dates.
    """
    prompt = (
        f"Compress the following historical text to ~{target_words} words. "
        f"{'Prioritize information relevant to: ' + question + '. ' if question else ''}"
        f"Preserve all specific dates, names, and causal relationships.\n\n{text[:2000]}"
    )
    result = client.generate(prompt, max_tokens=target_words * 2)
    compressed = result.text

    # Use compressed text for final answer
    if question:
        answer_prompt = f"Based on this compressed historical summary:\n{compressed}\n\nAnswer: {question}"
        answer_result = client.generate(answer_prompt, max_tokens=200)
        output = answer_result.text
        calls  = 2
    else:
        output = compressed
        calls  = 1

    return {
        "strategy":    "compression",
        "input_words": word_count(text),
        "compressed_words": word_count(compressed),
        "compression_ratio": round(word_count(compressed) / max(word_count(text), 1), 2),
        "output":      output,
        "latency_ms":  result.latency_ms,
        "llm_calls":   calls,
    }


# ── Strategy 5: Sliding window with memory ─────────────────────────────────────

def sliding_window_summarize(text: str, window_size: int = 200,
                              step: int = 150, question: str = "") -> dict:
    """
    Process text through overlapping windows.
    Each window gets context from the previous window's summary (running memory).
    """
    words   = text.split()
    calls   = 0
    running_summary = ""
    position = 0

    while position < len(words):
        window = " ".join(words[position:position + window_size])
        prompt = (
            f"{'Previous context: ' + running_summary + chr(10) if running_summary else ''}"
            f"New text:\n{window}\n\n"
            f"Update running summary in 2 sentences:"
        )
        result = client.generate(prompt, max_tokens=100)
        running_summary = result.text.strip()
        calls += 1
        position += step

    if question:
        q_prompt = f"Based on this summary:\n{running_summary}\n\nAnswer: {question}"
        result   = client.generate(q_prompt, max_tokens=200)
        output   = result.text
        calls   += 1
    else:
        output = running_summary

    return {
        "strategy":    "sliding_window",
        "input_words": word_count(text),
        "windows":     calls - (1 if question else 0),
        "output":      output,
        "latency_ms":  result.latency_ms,
        "llm_calls":   calls,
    }


# ── Comparison runner ──────────────────────────────────────────────────────────

@dataclass
class StrategyResult:
    strategy:    str
    output:      str
    llm_calls:   int
    input_words: int
    latency_ms:  int

def compare_strategies(text: str, question: str) -> list[StrategyResult]:
    results = []
    strategies = [
        ("truncation",     lambda: truncate_and_summarize(text, question=question)),
        ("map_reduce",     lambda: map_reduce_summarize(text, question=question)),
        ("compression",    lambda: compress_context(text, question=question)),
        ("sliding_window", lambda: sliding_window_summarize(text, question=question)),
    ]
    for name, fn in strategies:
        print(f"  Running {name}...")
        r = fn()
        results.append(StrategyResult(
            strategy=name, output=r["output"],
            llm_calls=r["llm_calls"], input_words=r["input_words"],
            latency_ms=r["latency_ms"],
        ))
    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Provider: {client.status()['active_provider']}\n")

    long_doc = build_long_document()
    question = "What were the main causes of imperial collapse across different civilizations?"

    print(f"Document length: {word_count(long_doc)} words")
    print(f"Question: {question}\n")

    # 1. Truncation baseline
    print("=== 1. TRUNCATION ===")
    r = truncate_and_summarize(long_doc, question=question)
    print(f"Coverage: {r['coverage_pct']}% | Calls: {r['llm_calls']}")
    print(f"Answer: {r['output'][:200]}\n")

    # 2. Map-reduce
    print("=== 2. MAP-REDUCE ===")
    r = map_reduce_summarize(long_doc, question=question)
    print(f"Chunks: {r['chunks']} | Calls: {r['llm_calls']}")
    print(f"Answer: {r['output'][:200]}\n")

    # 3. Hierarchical
    print("=== 3. HIERARCHICAL ===")
    r = hierarchical_summarize(long_doc, question=question)
    print(f"Levels: {r['levels']} | Calls: {r['llm_calls']}")
    print(f"Answer: {r['output'][:200]}\n")

    # 4. Context compression
    print("=== 4. COMPRESSION ===")
    r = compress_context(long_doc, question=question)
    print(f"Ratio: {r['compression_ratio']} | Calls: {r['llm_calls']}")
    print(f"Answer: {r['output'][:200]}\n")

    # 5. Sliding window
    print("=== 5. SLIDING WINDOW ===")
    r = sliding_window_summarize(long_doc, question=question)
    print(f"Windows: {r['windows']} | Calls: {r['llm_calls']}")
    print(f"Answer: {r['output'][:200]}\n")


if __name__ == "__main__":
    main()
