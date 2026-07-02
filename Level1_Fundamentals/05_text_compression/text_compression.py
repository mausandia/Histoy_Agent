"""
MODULE 05 — Text Compression & Chunking
Concept: How long texts are split, compressed, and prepared for LLMs.
Domain:  Universal History long-form texts — books, Wikipedia articles.

Key questions this module answers:
  - Why do we chunk text? (context window limits)
  - Fixed vs semantic vs sentence-aware chunking — what's the trade-off?
  - How does chunk overlap affect retrieval quality?
  - What information is lost during compression?
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import json
import re
import tiktoken
from dataclasses import dataclass
from backend.hybrid_client import client

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")

def _load(filename: str):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)

ENC = tiktoken.get_encoding("cl100k_base")

LONG_HISTORY_TEXT: str = _load("roman_empire_text.json")["text"]


@dataclass
class Chunk:
    text: str
    index: int
    token_count: int
    char_count: int
    strategy: str


def count_tokens(text: str) -> int:
    return len(ENC.encode(text))


# ── Chunking strategies ───────────────────────────────────────────────────────

def chunk_fixed(text: str, chunk_size: int = 200, overlap: int = 20) -> list[Chunk]:
    """Split by fixed token count with overlap."""
    tokens = ENC.encode(text)
    chunks = []
    i = 0
    idx = 0
    while i < len(tokens):
        chunk_tokens = tokens[i: i + chunk_size]
        chunk_text = ENC.decode(chunk_tokens)
        chunks.append(Chunk(chunk_text, idx, len(chunk_tokens), len(chunk_text), "fixed"))
        i += chunk_size - overlap
        idx += 1
    return chunks


def chunk_sentence(text: str, max_tokens: int = 200, overlap_sentences: int = 1) -> list[Chunk]:
    """Split at sentence boundaries, respecting token limit."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks = []
    current_sentences = []
    current_tokens = 0
    idx = 0

    for sentence in sentences:
        sentence_tokens = count_tokens(sentence)
        if current_tokens + sentence_tokens > max_tokens and current_sentences:
            chunk_text = " ".join(current_sentences)
            chunks.append(Chunk(chunk_text, idx, count_tokens(chunk_text), len(chunk_text), "sentence"))
            idx += 1
            current_sentences = current_sentences[-overlap_sentences:]
            current_tokens = sum(count_tokens(s) for s in current_sentences)
        current_sentences.append(sentence)
        current_tokens += sentence_tokens

    if current_sentences:
        chunk_text = " ".join(current_sentences)
        chunks.append(Chunk(chunk_text, idx, count_tokens(chunk_text), len(chunk_text), "sentence"))

    return chunks


def chunk_paragraph(text: str, max_tokens: int = 300) -> list[Chunk]:
    """Split at paragraph boundaries."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current_paras = []
    current_tokens = 0
    idx = 0

    for para in paragraphs:
        para_tokens = count_tokens(para)
        if current_tokens + para_tokens > max_tokens and current_paras:
            chunk_text = "\n\n".join(current_paras)
            chunks.append(Chunk(chunk_text, idx, count_tokens(chunk_text), len(chunk_text), "paragraph"))
            idx += 1
            current_paras = []
            current_tokens = 0
        current_paras.append(para)
        current_tokens += para_tokens

    if current_paras:
        chunk_text = "\n\n".join(current_paras)
        chunks.append(Chunk(chunk_text, idx, count_tokens(chunk_text), len(chunk_text), "paragraph"))

    return chunks


def print_chunking_report(chunks: list[Chunk], strategy: str):
    token_counts = [c.token_count for c in chunks]
    print(f"\n--- {strategy.upper()} CHUNKING ---")
    print(f"  Total chunks : {len(chunks)}")
    print(f"  Avg tokens   : {sum(token_counts)/len(token_counts):.0f}")
    print(f"  Min/Max tokens: {min(token_counts)} / {max(token_counts)}")
    for i, chunk in enumerate(chunks[:2]):
        print(f"\n  Chunk {i} preview: {chunk.text[:120].strip()}...")


def ask_llm_to_summarize_chunk(chunk: Chunk):
    """Demonstrate lossy compression: summarize a chunk."""
    prompt = (
        f"Summarize the following historical text in exactly 2 sentences, "
        f"retaining only the most important facts:\n\n{chunk.text}"
    )
    result = client.generate(prompt, max_tokens=100)
    original_tokens = chunk.token_count
    summary_tokens = count_tokens(result.text)
    ratio = original_tokens / max(summary_tokens, 1)
    print(f"\n[COMPRESSION DEMO — {result.provider} — {result.latency_ms}ms]")
    print(f"  Original: {original_tokens} tokens")
    print(f"  Summary : {summary_tokens} tokens ({ratio:.1f}x compression)")
    print(f"  Text: {result.text}")


def main():
    total_tokens = count_tokens(LONG_HISTORY_TEXT)
    print(f"Source text: {len(LONG_HISTORY_TEXT)} chars, {total_tokens} tokens")
    print(f"Client status: {client.status()['active_provider']}")

    fixed_chunks = chunk_fixed(LONG_HISTORY_TEXT, chunk_size=200, overlap=20)
    sentence_chunks = chunk_sentence(LONG_HISTORY_TEXT, max_tokens=200, overlap_sentences=1)
    para_chunks = chunk_paragraph(LONG_HISTORY_TEXT, max_tokens=300)

    print_chunking_report(fixed_chunks, "fixed (200 tokens, 20 overlap)")
    print_chunking_report(sentence_chunks, "sentence-aware (200 tokens)")
    print_chunking_report(para_chunks, "paragraph-aware (300 tokens)")

    print("\n=== LOSSY COMPRESSION DEMO ===")
    ask_llm_to_summarize_chunk(para_chunks[1])


if __name__ == "__main__":
    main()
