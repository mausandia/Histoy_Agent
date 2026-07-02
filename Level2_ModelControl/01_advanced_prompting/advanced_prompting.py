"""
MODULE 2.01 — Advanced Prompting
Concept: Control LLM reasoning quality through prompt structure, not model size.
Domain:  Historical causality analysis using Universal History passages.

Techniques covered:
  1. Few-shot prompting        — examples in context steer style and format
  2. Chain-of-thought (CoT)   — "think step by step" unlocks reasoning
  3. Self-consistency         — majority-vote over N samples reduces variance
  4. Role prompting           — persona shifts knowledge emphasis
  5. Prompt chaining          — pipeline of prompts, each refining the last
"""

import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from backend.hybrid_client import client

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")

def load_data(filename):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)

FEW_SHOT_EXAMPLES = load_data("few_shot_examples.json")
KB = load_data("knowledge_base.json")


# ── 1. Few-shot prompting ─────────────────────────────────────────────────────

def few_shot_causal_extraction(text: str) -> str:
    """Extract cause-and-effect from unstructured historical text using few-shot."""
    cot_examples = [e for e in FEW_SHOT_EXAMPLES if e["technique"] == "few_shot"]

    shots = "\n\n".join([
        f"Q: {e['question']}\nA: {e['answer']}"
        for e in cot_examples
    ])

    prompt = (
        f"Extract the key cause-and-effect relationship from historical text.\n"
        f"Return JSON with keys: cause, effect, mechanism.\n\n"
        f"Examples:\n{shots}\n\n"
        f"Now extract from:\nQ: {text}\nA:"
    )
    result = client.generate(prompt, max_tokens=200)
    return result.text


# ── 2. Chain-of-thought ───────────────────────────────────────────────────────

def chain_of_thought_analysis(question: str, force_cloud: bool = False) -> dict:
    """
    Zero-shot CoT: append 'Think step by step' to unlock reasoning.
    Returns both the reasoning chain and the final answer.
    """
    cot_examples = [e for e in FEW_SHOT_EXAMPLES if e["technique"] == "chain_of_thought"]
    shots = "\n\n".join([
        f"Question: {e['question']}\nReasoning:\n{e['reasoning']}\nAnswer: {e['answer']}"
        for e in cot_examples
    ])

    prompt = (
        f"You are a historian analyzing historical causality.\n\n"
        f"Here are examples of step-by-step historical analysis:\n{shots}\n\n"
        f"Now analyze this question using the same step-by-step approach:\n"
        f"Question: {question}\nReasoning:"
    )
    result = client.generate(
        prompt,
        system="You are a rigorous historian. Always reason step by step before concluding.",
        max_tokens=600,
        force_cloud=force_cloud,
    )
    text = result.text

    # Split reasoning from answer if model follows the pattern
    parts = text.split("Answer:")
    reasoning = parts[0].strip()
    answer = parts[1].strip() if len(parts) > 1 else "See reasoning above."

    return {
        "question": question,
        "reasoning": reasoning,
        "answer": answer,
        "provider": result.provider,
        "model": result.model,
        "latency_ms": result.latency_ms,
    }


# ── 3. Self-consistency ───────────────────────────────────────────────────────

def self_consistency(question: str, n: int = 3, temperature_hint: str = "varied") -> dict:
    """
    Run the same question N times and aggregate.
    Variance across answers signals uncertainty; consensus signals reliability.
    Note: Ollama temperature is set per-request via options.
    """
    import requests, time

    answers = []
    for i in range(n):
        # Use slightly different phrasings to simulate temperature variation
        variants = [
            f"Briefly answer: {question}",
            f"In 2-3 sentences, what is the answer to: {question}",
            f"Give a concise historical answer to: {question}",
        ]
        prompt = variants[i % len(variants)]
        result = client.generate(prompt, max_tokens=150)
        answers.append(result.text.strip())
        print(f"  Sample {i+1}: {result.text[:80].strip()}...")

    # Simple agreement check: are the first 50 chars similar?
    unique_starts = set(a[:50].lower() for a in answers)
    consistency_score = 1.0 - (len(unique_starts) - 1) / max(len(answers) - 1, 1)

    return {
        "question": question,
        "answers": answers,
        "consistency_score": round(consistency_score, 2),
        "n_samples": n,
    }


# ── 4. Role prompting ─────────────────────────────────────────────────────────

HISTORIAN_ROLES = {
    "military": "You are a military historian specializing in ancient warfare, strategy, and the role of armed forces in empire building and collapse.",
    "economic": "You are an economic historian focusing on trade networks, currency systems, taxation, and the material causes of civilizational change.",
    "cultural": "You are a cultural anthropologist examining how religion, art, language, and social structures shaped historical trajectories.",
    "political": "You are a political scientist analyzing governance systems, power structures, succession crises, and institutional design in history.",
}

def role_prompting_comparison(question: str) -> list[dict]:
    """Run the same question through 4 different historian personas and compare emphasis."""
    results = []
    for role_name, system_prompt in HISTORIAN_ROLES.items():
        result = client.generate(question, system=system_prompt, max_tokens=200)
        results.append({
            "role": role_name,
            "answer": result.text.strip(),
            "latency_ms": result.latency_ms,
        })
        print(f"  [{role_name}]: {result.text[:100].strip()}...")
    return results


# ── 5. Prompt chaining ────────────────────────────────────────────────────────

def prompt_chain_historical_report(topic: str) -> dict:
    """
    3-stage prompt chain:
      Stage 1: Identify key events related to the topic
      Stage 2: Analyze the most significant event in depth
      Stage 3: Write a structured summary with modern implications
    Each stage's output becomes the next stage's input.
    """
    # Stage 1: Event identification
    s1_prompt = f"List the 5 most historically significant events related to '{topic}'. One per line, format: [DATE] EVENT_NAME — one-sentence description."
    s1_result = client.generate(s1_prompt, max_tokens=250)
    events_list = s1_result.text.strip()

    print(f"Stage 1 ({s1_result.latency_ms}ms): {len(events_list.splitlines())} events identified")

    # Stage 2: Deep analysis of the most significant event
    s2_prompt = (
        f"From this list of events about '{topic}':\n{events_list}\n\n"
        f"Identify the single MOST SIGNIFICANT event and explain its causes and consequences in 3 paragraphs."
    )
    s2_result = client.generate(s2_prompt, max_tokens=400)
    deep_analysis = s2_result.text.strip()

    print(f"Stage 2 ({s2_result.latency_ms}ms): Deep analysis generated")

    # Stage 3: Synthesis with modern lens
    s3_prompt = (
        f"Based on this historical analysis:\n{deep_analysis}\n\n"
        f"Write a 2-sentence conclusion about what modern societies can learn from this history of '{topic}'."
    )
    s3_result = client.generate(s3_prompt, max_tokens=150)
    modern_lesson = s3_result.text.strip()

    print(f"Stage 3 ({s3_result.latency_ms}ms): Modern lesson synthesized")

    return {
        "topic": topic,
        "stage1_events": events_list,
        "stage2_analysis": deep_analysis,
        "stage3_lesson": modern_lesson,
        "total_latency_ms": s1_result.latency_ms + s2_result.latency_ms + s3_result.latency_ms,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Provider: {client.status()['active_provider']}\n")

    # 1. Few-shot causal extraction
    print("=== 1. FEW-SHOT CAUSAL EXTRACTION ===")
    text = "The Black Death killed 30-60% of Europe's population between 1347-1351. Labor became scarce, wages rose, and peasants gained bargaining power that accelerated the end of feudalism."
    print(f"Input: {text[:80]}...")
    extracted = few_shot_causal_extraction(text)
    print(f"Extracted: {extracted}\n")

    # 2. Chain-of-thought
    print("=== 2. CHAIN-OF-THOUGHT ===")
    question = "Why did the Islamic Golden Age end?"
    cot = chain_of_thought_analysis(question)
    print(f"Q: {cot['question']}")
    print(f"Reasoning:\n{cot['reasoning'][:400]}...")
    print(f"Answer: {cot['answer']}\n")

    # 3. Self-consistency
    print("=== 3. SELF-CONSISTENCY (3 samples) ===")
    question = "What was the most consequential invention of the ancient world?"
    sc = self_consistency(question, n=3)
    print(f"Consistency score: {sc['consistency_score']} (1.0 = full agreement)\n")

    # 4. Role prompting
    print("=== 4. ROLE PROMPTING ===")
    question = "Why did the Roman Empire collapse?"
    print(f"Question: {question}")
    role_results = role_prompting_comparison(question)
    print()

    # 5. Prompt chaining
    print("=== 5. PROMPT CHAINING ===")
    topic = "Silk Road"
    report = prompt_chain_historical_report(topic)
    print(f"\nModern lesson: {report['stage3_lesson']}")
    print(f"Total latency: {report['total_latency_ms']}ms")


if __name__ == "__main__":
    main()
