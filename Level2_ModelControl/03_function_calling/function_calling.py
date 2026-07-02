"""
MODULE 2.03 — Function Calling (Tool Use)
Concept: LLM decides which tools to call and with what arguments; your code executes them.
Domain:  History research agent that calls search, timeline, and comparison tools.

Key questions:
  - What is the tool use loop? (model → tool_call → execute → result → model)
  - How does the model decide WHICH tool to call?
  - What happens when the model calls multiple tools?
  - How do you handle tool errors gracefully?
"""

import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import anthropic
import numpy as np
from backend.hybrid_client import client as hybrid_client

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")

def load_data(filename):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)

# Load tool definitions and knowledge base
TOOL_DEFS = load_data("tool_definitions.json")
KB        = load_data("knowledge_base.json")

MODEL = "claude-haiku-4-5-20251001"
anthropic_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY", ""))


# ── Tool implementations ──────────────────────────────────────────────────────

def _cosine(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def tool_search_history(query: str, top_k: int = 3) -> str:
    """Semantic search over the knowledge base."""
    q_vec = hybrid_client.embed(query).vector
    scored = []
    for entry in KB:
        # Embed KB entry text (uses Ollama if available)
        entry_vec = hybrid_client.embed(f"{entry['title']}: {entry['text']}").vector
        score = _cosine(q_vec, entry_vec)
        scored.append((score, entry))
    scored.sort(reverse=True)
    results = scored[:top_k]
    output = []
    for score, entry in results:
        output.append(f"[{entry['id']}] {entry['title']} (score: {score:.3f})\n{entry['text']}")
    return "\n\n".join(output)


def tool_get_empire_timeline(empire_name: str) -> str:
    """Return timeline info for a named empire from the KB."""
    empire_name_lower = empire_name.lower()
    matches = [e for e in KB if empire_name_lower in e["title"].lower()
               or any(empire_name_lower in t for t in e.get("tags", []))]
    if not matches:
        return f"No timeline data found for '{empire_name}' in the knowledge base."
    entry = matches[0]
    return f"Timeline for {empire_name}:\n{entry['text']}"


def tool_calculate_time_span(start_date: str, end_date: str) -> str:
    """Calculate years between two dates and note context."""
    def parse_year(date_str: str) -> int:
        date_str = date_str.strip()
        if "BCE" in date_str:
            return -int(date_str.replace("BCE", "").strip())
        return int(date_str.replace("CE", "").strip())

    try:
        start_year = parse_year(start_date)
        end_year   = parse_year(end_date)
        span       = abs(end_year - start_year)

        # Find KB events in that range
        context_events = []
        for entry in KB:
            # Simple heuristic: check if entry tags contain years in range
            for tag in entry.get("tags", []):
                if tag.endswith("CE") or tag.endswith("BCE"):
                    try:
                        ev_year = parse_year(tag)
                        if min(start_year, end_year) <= ev_year <= max(start_year, end_year):
                            context_events.append(entry["title"])
                    except ValueError:
                        pass

        result = f"{span} years between {start_date} and {end_date}."
        if context_events:
            result += f"\nNotable events in this period: {', '.join(set(context_events))}"
        return result
    except Exception as e:
        return f"Could not parse dates: {e}"


def tool_compare_civilizations(civilization_a: str, civilization_b: str,
                                dimensions: list[str] | None = None) -> str:
    """Generate a comparison using the hybrid LLM client."""
    dims = dimensions or ["governance", "economy", "military"]
    prompt = (
        f"Compare '{civilization_a}' and '{civilization_b}' across these dimensions: {', '.join(dims)}.\n"
        f"For each dimension, give one sentence about each civilization."
    )
    result = hybrid_client.generate(prompt, max_tokens=300)
    return result.text


def tool_get_causality_chain(trigger: str, outcome: str) -> str:
    """Generate a causality chain using the hybrid LLM client."""
    prompt = (
        f"List 3-5 intermediate historical steps between:\n"
        f"TRIGGER: {trigger}\n"
        f"OUTCOME: {outcome}\n"
        f"Format: Step 1: ..., Step 2: ..., etc."
    )
    result = hybrid_client.generate(prompt, max_tokens=200)
    return result.text


# ── Tool dispatcher ───────────────────────────────────────────────────────────

TOOL_MAP = {
    "search_history":        lambda args: tool_search_history(**args),
    "get_empire_timeline":   lambda args: tool_get_empire_timeline(**args),
    "calculate_time_span":   lambda args: tool_calculate_time_span(**args),
    "compare_civilizations": lambda args: tool_compare_civilizations(**args),
    "get_causality_chain":   lambda args: tool_get_causality_chain(**args),
}

def execute_tool(tool_name: str, tool_input: dict) -> str:
    """Execute a tool by name and return its string result."""
    if tool_name not in TOOL_MAP:
        return f"Unknown tool: {tool_name}"
    try:
        return TOOL_MAP[tool_name](tool_input)
    except Exception as e:
        return f"Tool '{tool_name}' error: {type(e).__name__}: {e}"


# ── Tool use loop ─────────────────────────────────────────────────────────────

def run_agent(user_question: str, max_iterations: int = 5, verbose: bool = True) -> str:
    """
    Full tool-use loop:
      1. Send question + tool definitions to the model
      2. If model returns tool_use blocks, execute them
      3. Feed results back as tool_result messages
      4. Repeat until model returns a text response (no more tool calls)
    """
    messages = [{"role": "user", "content": user_question}]
    iteration = 0

    while iteration < max_iterations:
        iteration += 1
        if verbose:
            print(f"\n[Iteration {iteration}] Calling model...")

        response = anthropic_client.messages.create(
            model=MODEL,
            max_tokens=1024,
            tools=TOOL_DEFS,
            messages=messages,
        )

        if verbose:
            print(f"  Stop reason: {response.stop_reason}")

        # Model finished — extract final text answer
        if response.stop_reason == "end_turn":
            for block in response.content:
                if hasattr(block, "text"):
                    return block.text
            return "(No text response)"

        # Model wants to use tools
        if response.stop_reason == "tool_use":
            # Add assistant's response (including tool_use blocks) to messages
            messages.append({"role": "assistant", "content": response.content})

            # Execute each tool call and collect results
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    if verbose:
                        print(f"  Tool call: {block.name}({json.dumps(block.input)[:80]})")
                    result_text = execute_tool(block.name, block.input)
                    if verbose:
                        print(f"  Result: {result_text[:120]}...")
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result_text,
                    })

            # Feed tool results back to model
            messages.append({"role": "user", "content": tool_results})

    return "Max iterations reached without a final answer."


# ── Main ──────────────────────────────────────────────────────────────────────

RESEARCH_QUESTIONS = [
    "How many years passed between the fall of Rome (476 CE) and the fall of Constantinople (1453 CE)? What major events happened in between?",
    "Compare the Roman Empire and Han Dynasty in terms of governance and military, then search for relevant historical context.",
    "Trace the causality chain from the Black Death to the Renaissance, and search for supporting evidence.",
]

def main():
    print("=== FUNCTION CALLING — History Research Agent ===")
    print(f"Tools available: {[t['name'] for t in TOOL_DEFS]}\n")

    for i, question in enumerate(RESEARCH_QUESTIONS, 1):
        print(f"\n{'='*60}")
        print(f"Question {i}: {question}")
        print("="*60)
        answer = run_agent(question, verbose=True)
        print(f"\nFinal Answer:\n{answer}")


if __name__ == "__main__":
    main()
