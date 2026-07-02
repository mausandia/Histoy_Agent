"""
MODULE 3.02 — ReAct Agent (Reason + Act)
Concept: The model explicitly outputs its reasoning before each action,
         creating an auditable trace of Thought → Action → Observation cycles.

ReAct trace format:
  Thought: I need to find what caused the fall of Rome...
  Action: search_history
  Action Input: {"query": "fall of Rome causes"}
  Observation: [kb_001] Causes of Roman Fall: military overextension...
  Thought: I have the causes. Now I should check the timeline.
  Action: calculate_time_span
  Action Input: {"start_date": "27 BCE", "end_date": "476 CE"}
  Observation: 503 years between 27 BCE and 476 CE.
  Answer: The Roman Empire lasted 503 years and fell due to...

Key questions:
  - Why does explicit reasoning improve tool selection quality?
  - How does ReAct differ from a plain tool-use loop?
  - What is the risk of long reasoning chains? (token cost, drift)
  - When should you stop the ReAct loop?
"""

import sys, os, json, re
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import numpy as np
from dataclasses import dataclass, field
from backend.hybrid_client import client as hybrid

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")

def load_data(filename):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)

KB        = load_data("knowledge_base.json")
TOOL_DEFS = load_data("tool_definitions.json")


# ── Tool implementations (reuse from L2) ──────────────────────────────────────

def _cosine(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def tool_search_history(query: str, top_k: int = 3) -> str:
    q_vec = hybrid.embed(query).vector
    scored = sorted(
        [(_cosine(q_vec, hybrid.embed(f"{e['title']}: {e['text']}").vector), e) for e in KB],
        reverse=True
    )
    return "\n\n".join(f"[{e['id']}] {e['title']}\n{e['text']}" for _, e in scored[:top_k])

def tool_get_empire_timeline(empire_name: str) -> str:
    matches = [e for e in KB if empire_name.lower() in e["title"].lower()]
    return matches[0]["text"] if matches else f"No data for '{empire_name}'"

def tool_calculate_time_span(start_date: str, end_date: str) -> str:
    def parse(d):
        d = d.strip()
        return -int(d.replace("BCE","").strip()) if "BCE" in d else int(d.replace("CE","").strip())
    try:
        span = abs(parse(end_date) - parse(start_date))
        return f"{span} years between {start_date} and {end_date}."
    except Exception as e:
        return f"Parse error: {e}"

def tool_compare_civilizations(civilization_a: str, civilization_b: str, dimensions=None) -> str:
    dims = dimensions or ["governance", "economy", "military"]
    return hybrid.generate(
        f"Compare '{civilization_a}' and '{civilization_b}' across {', '.join(dims)}. One sentence each.",
        max_tokens=200
    ).text

def tool_get_causality_chain(trigger: str, outcome: str) -> str:
    return hybrid.generate(
        f"List 3-5 steps between TRIGGER: {trigger} and OUTCOME: {outcome}. Format: Step 1: ...",
        max_tokens=200
    ).text

TOOLS = {
    "search_history":        tool_search_history,
    "get_empire_timeline":   tool_get_empire_timeline,
    "calculate_time_span":   tool_calculate_time_span,
    "compare_civilizations": tool_compare_civilizations,
    "get_causality_chain":   tool_get_causality_chain,
}

TOOL_DESCRIPTIONS = "\n".join([
    f"- {t['name']}: {t['description']}" for t in TOOL_DEFS
])


# ── ReAct trace datastructures ────────────────────────────────────────────────

@dataclass
class ReActStep:
    thought:     str
    action:      str
    action_input: dict
    observation: str

@dataclass
class ReActTrace:
    question:  str
    steps:     list[ReActStep] = field(default_factory=list)
    answer:    str = ""
    total_thoughts: int = 0

    def render(self) -> str:
        lines = [f"Question: {self.question}\n"]
        for i, step in enumerate(self.steps, 1):
            lines.append(f"Thought {i}: {step.thought}")
            lines.append(f"Action: {step.action}")
            lines.append(f"Action Input: {json.dumps(step.action_input)}")
            lines.append(f"Observation: {step.observation[:200]}\n")
        if self.answer:
            lines.append(f"Answer: {self.answer}")
        return "\n".join(lines)


# ── ReAct system prompt ───────────────────────────────────────────────────────

REACT_SYSTEM = f"""You are a history research agent. Answer questions by reasoning step by step and using tools.

Available tools:
{TOOL_DESCRIPTIONS}

Use this EXACT format — do not deviate:
Thought: [your reasoning about what to do next]
Action: [tool name from the list above]
Action Input: [JSON object with the tool's arguments]

When you have enough information to answer, use:
Thought: [final reasoning]
Action: final_answer
Action Input: {{"answer": "[your complete answer]"}}

Start every response with "Thought:"
"""


# ── ReAct loop ────────────────────────────────────────────────────────────────

def parse_react_output(text: str) -> tuple[str, str, dict]:
    """Parse a ReAct model output into (thought, action, action_input)."""
    thought_match = re.search(r"Thought:(.*?)(?=Action:|$)", text, re.DOTALL)
    action_match  = re.search(r"Action:\s*(\w+)", text)
    input_match   = re.search(r"Action Input:\s*(\{.*?\})", text, re.DOTALL)

    thought      = thought_match.group(1).strip() if thought_match else text.strip()
    action       = action_match.group(1).strip()  if action_match  else "final_answer"
    action_input = {}
    if input_match:
        try:
            action_input = json.loads(input_match.group(1))
        except json.JSONDecodeError:
            pass

    return thought, action, action_input


def run_react(question: str, max_steps: int = 6, verbose: bool = True) -> ReActTrace:
    """Execute the ReAct loop and return a full trace."""
    trace    = ReActTrace(question=question)
    history  = []       # accumulates Thought/Action/Observation for context

    for step_num in range(1, max_steps + 1):
        # Build the prompt from accumulated history
        context = "\n".join(history) if history else ""
        prompt  = f"Question: {question}\n{context}\nThought:"

        result = hybrid.generate(
            "Thought:" + prompt.split("Thought:")[-1],
            system=REACT_SYSTEM,
            max_tokens=400,
        )
        output = "Thought:" + result.text if not result.text.startswith("Thought:") else result.text

        thought, action, action_input = parse_react_output(output)
        trace.total_thoughts += 1

        if verbose:
            print(f"\n[Step {step_num}]")
            print(f"  Thought: {thought[:120]}")
            print(f"  Action : {action}")
            print(f"  Input  : {json.dumps(action_input)[:80]}")

        if action == "final_answer":
            trace.answer = action_input.get("answer", thought)
            if verbose:
                print(f"\n  → FINAL ANSWER: {trace.answer[:200]}")
            break

        # Execute tool
        if action in TOOLS:
            observation = TOOLS[action](action_input)
        else:
            observation = f"Unknown tool '{action}'. Available: {list(TOOLS.keys())}"

        if verbose:
            print(f"  Obs    : {observation[:120]}...")

        # Append to history for next step
        history.append(f"Thought: {thought}")
        history.append(f"Action: {action}")
        history.append(f"Action Input: {json.dumps(action_input)}")
        history.append(f"Observation: {observation[:300]}")

        trace.steps.append(ReActStep(thought, action, action_input, observation))

    return trace


# ── Trace analysis ────────────────────────────────────────────────────────────

def compare_react_vs_direct(question: str) -> dict:
    """Compare ReAct agent vs direct generation on the same question."""
    # Direct
    direct = hybrid.generate(
        question,
        system="You are a knowledgeable historian.",
        max_tokens=300,
    )
    # ReAct
    trace = run_react(question, verbose=False)
    return {
        "question":      question,
        "direct_answer": direct.text[:300],
        "react_answer":  trace.answer[:300],
        "react_steps":   len(trace.steps),
        "tools_used":    [s.action for s in trace.steps],
    }


# ── Main ──────────────────────────────────────────────────────────────────────

RESEARCH_QUESTIONS = [
    "How many years separated the fall of Rome and the fall of Constantinople, and what were the main causes of each?",
    "Compare the governance of the Roman Republic and the Han Dynasty, then trace the causality chain from the Roman Republic to the Roman Empire.",
    "Search for information about the Black Death and explain its economic consequences using a step-by-step reasoning chain.",
]

def main():
    print(f"Provider: {hybrid.status()['active_provider']}\n")

    print("=== REACT TRACE (single question) ===")
    trace = run_react(RESEARCH_QUESTIONS[0], verbose=True)
    print(f"\n--- Full Trace ---")
    print(trace.render())

    print("\n=== REACT vs DIRECT COMPARISON ===")
    for q in RESEARCH_QUESTIONS[1:]:
        cmp = compare_react_vs_direct(q)
        print(f"\nQ: {cmp['question'][:70]}")
        print(f"  Tools used    : {cmp['tools_used']}")
        print(f"  Direct answer : {cmp['direct_answer'][:120]}...")
        print(f"  ReAct answer  : {cmp['react_answer'][:120]}...")

    print("\n=== SAVING TRACES ===")
    traces = [run_react(q, verbose=False) for q in RESEARCH_QUESTIONS]
    output = []
    for t in traces:
        output.append({
            "question": t.question,
            "steps":    [{"thought": s.thought, "action": s.action, "observation": s.observation[:150]} for s in t.steps],
            "answer":   t.answer,
        })
    path = os.path.join(DATA_DIR, "react_traces.json")
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved {len(traces)} traces → {path}")


if __name__ == "__main__":
    main()
