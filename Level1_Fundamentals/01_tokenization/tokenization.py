"""
MODULE 01 — Tokenization
Concept: How text is split into tokens before entering any LLM.
Domain:  Universal History passages.

Key questions this module answers:
  - What is a token? (not always a word)
  - Why does "Mesopotamia" cost more tokens than "Rome"?
  - How does tokenization affect cost and context limits?
  - How do different tokenizers compare (BPE, WordPiece)?
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import json
import tiktoken
from transformers import AutoTokenizer
from backend.hybrid_client import client

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")

def _load(filename: str):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)

HISTORY_PASSAGES: dict[str, str] = _load("history_passages.json")


# ── Tokenizers ────────────────────────────────────────────────────────────────

def load_tokenizers() -> dict:
    """Load multiple tokenizers for comparison."""
    tokenizers = {}

    # GPT-4 / OpenAI tokenizer (BPE)
    tokenizers["cl100k_base"] = tiktoken.get_encoding("cl100k_base")

    # BERT tokenizer (WordPiece) — good for seeing subword splits
    tokenizers["bert"] = AutoTokenizer.from_pretrained("bert-base-uncased")

    return tokenizers


def tokenize_passage(text: str, tokenizers: dict) -> dict:
    """Tokenize a passage with all available tokenizers."""
    results = {}

    enc = tokenizers["cl100k_base"]
    token_ids = enc.encode(text)
    results["gpt4_bpe"] = {
        "ids": token_ids,
        "tokens": [enc.decode([t]) for t in token_ids],
        "count": len(token_ids),
    }

    bert = tokenizers["bert"]
    bert_tokens = bert.tokenize(text)
    results["bert_wordpiece"] = {
        "tokens": bert_tokens,
        "count": len(bert_tokens),
    }

    return results


def print_tokenization_report(name: str, text: str, result: dict):
    print(f"\n{'='*60}")
    print(f"PASSAGE: {name.upper()}")
    print(f"{'='*60}")
    print(f"Text ({len(text)} chars):\n  {text[:120]}...")

    gpt = result["gpt4_bpe"]
    bert = result["bert_wordpiece"]

    print(f"\nGPT-4 BPE tokens ({gpt['count']}):")
    print(f"  {gpt['tokens'][:20]}{'...' if len(gpt['tokens']) > 20 else ''}")

    print(f"\nBERT WordPiece tokens ({bert['count']}):")
    print(f"  {bert['tokens'][:20]}{'...' if len(bert['tokens']) > 20 else ''}")

    ratio = gpt["count"] / len(text.split())
    print(f"\nToken/word ratio (GPT-4): {ratio:.2f}x")
    print(f"Context cost at 128k limit: {gpt['count']/128000*100:.2f}% of GPT-4 window")


# ── LLM-assisted analysis ─────────────────────────────────────────────────────

def ask_llm_about_tokenization(passage_name: str, token_data: dict):
    """Use the hybrid client to explain why certain words cost more tokens."""
    expensive_tokens = [t for t in token_data["gpt4_bpe"]["tokens"] if len(t) < 3]
    prompt = (
        f"I tokenized a historical passage about '{passage_name}' using GPT-4's BPE tokenizer. "
        f"It produced {token_data['gpt4_bpe']['count']} tokens. "
        f"The first 10 tokens are: {token_data['gpt4_bpe']['tokens'][:10]}. "
        f"Explain in 3 bullet points why BPE tokenization splits words the way it does, "
        f"using a historical example from this passage."
    )
    system = "You are a concise AI tutor explaining NLP fundamentals through Universal History examples."
    result = client.generate(prompt, system=system, max_tokens=256)
    print(f"\n[{result.provider.upper()} — {result.model} — {result.latency_ms}ms]")
    print(result.text)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading tokenizers...")
    tokenizers = load_tokenizers()
    print(f"Client status: {client.status()}")

    for name, text in HISTORY_PASSAGES.items():
        result = tokenize_passage(text, tokenizers)
        print_tokenization_report(name, text, result)

    # Deep-dive on one passage with LLM explanation
    print("\n\n=== LLM EXPLANATION OF TOKENIZATION ===")
    passage_name = "silk_road"
    result = tokenize_passage(HISTORY_PASSAGES[passage_name], tokenizers)
    ask_llm_about_tokenization(passage_name, result)


if __name__ == "__main__":
    main()
