"""
MODULE 03 — Transformers & Attention
Concept: How the Transformer architecture processes sequences via self-attention.
Domain:  Attention patterns on historical texts — which words attend to which.

Key questions this module answers:
  - What is the attention mechanism?
  - Why does "emperor" attend strongly to "conquered"?
  - What is multi-head attention and why multiple heads?
  - How does positional encoding preserve word order?
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import json
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModel
from backend.hybrid_client import client

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")

def _load(filename: str):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)

MODEL_NAME = "bert-base-uncased"

HISTORICAL_SENTENCES: list[str] = _load("historical_sentences.json")


def load_model():
    print(f"Loading {MODEL_NAME} for attention extraction...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME, output_attentions=True)
    model.eval()
    return tokenizer, model


def extract_attention(sentence: str, tokenizer, model) -> tuple[list[str], torch.Tensor]:
    inputs = tokenizer(sentence, return_tensors="pt")
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    with torch.no_grad():
        outputs = model(**inputs)
    # attentions: tuple of (1, num_heads, seq_len, seq_len) per layer
    attentions = outputs.attentions
    return tokens, attentions


def plot_attention_head(tokens: list[str], attention_matrix: torch.Tensor, layer: int, head: int, title: str):
    """Plot a single attention head as a heatmap."""
    attn = attention_matrix[layer][0, head].numpy()
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        attn,
        xticklabels=tokens,
        yticklabels=tokens,
        cmap="Blues",
        annot=len(tokens) <= 15,
        fmt=".2f",
    )
    plt.title(f"{title}\nLayer {layer+1}, Head {head+1}")
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    output_path = os.path.join(os.path.dirname(__file__), f"attention_L{layer+1}_H{head+1}.png")
    plt.savefig(output_path, dpi=150)
    print(f"Saved: {output_path}")
    plt.show()


def find_high_attention_pairs(tokens: list[str], attentions: tuple, layer: int = 5) -> list[tuple]:
    """Find the top token pairs with highest average attention across all heads."""
    # Average over heads for the given layer
    avg_attn = attentions[layer][0].mean(dim=0).numpy()
    pairs = []
    for i in range(len(tokens)):
        for j in range(len(tokens)):
            if i != j and tokens[i] not in ["[CLS]", "[SEP]"] and tokens[j] not in ["[CLS]", "[SEP]"]:
                pairs.append((tokens[i], tokens[j], float(avg_attn[i, j])))
    return sorted(pairs, key=lambda x: x[2], reverse=True)[:10]


def explain_attention_with_llm(sentence: str, top_pairs: list[tuple]):
    """Ask the LLM to explain why these token pairs have high attention."""
    pairs_str = ", ".join([f"'{a}' → '{b}' ({score:.2f})" for a, b, score in top_pairs[:5]])
    prompt = (
        f"In the historical sentence: '{sentence}'\n"
        f"The BERT model shows highest attention between these token pairs: {pairs_str}.\n"
        f"Explain in 3 bullet points why the self-attention mechanism would weight "
        f"these pairs highly from a historical and linguistic perspective."
    )
    system = "You are a concise AI tutor explaining Transformer attention through historical text examples."
    result = client.generate(prompt, system=system, max_tokens=300)
    print(f"\n[{result.provider.upper()} — {result.model} — {result.latency_ms}ms]")
    print(result.text)


def main():
    tokenizer, model = load_model()

    sentence = HISTORICAL_SENTENCES[2]  # Napoleon sentence
    print(f"\nAnalyzing: '{sentence}'")

    tokens, attentions = extract_attention(sentence, tokenizer, model)
    print(f"Tokens ({len(tokens)}): {tokens}")
    print(f"Layers: {len(attentions)}, Heads per layer: {attentions[0].shape[1]}")

    # Visualize layer 6 (middle), head 1
    plot_attention_head(tokens, attentions, layer=5, head=0, title=sentence[:50])

    # Find high-attention pairs
    print("\n=== TOP ATTENTION PAIRS (Layer 6, avg over heads) ===")
    top_pairs = find_high_attention_pairs(tokens, attentions, layer=5)
    for src, tgt, score in top_pairs:
        print(f"  {score:.3f}  '{src}' → '{tgt}'")

    # LLM explanation
    print("\n=== LLM EXPLANATION ===")
    explain_attention_with_llm(sentence, top_pairs)


if __name__ == "__main__":
    main()
