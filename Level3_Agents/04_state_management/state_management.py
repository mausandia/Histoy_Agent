"""
MODULE 3.04 — State Management
Concept: Complex agent tasks require explicit state — tracking progress,
         intermediate results, and the current phase of a multi-step workflow.

State machine for historical research:
  PLANNING → SEARCHING → ANALYZING → DRAFTING → REVIEWING → DONE

Key questions:
  - Why is implicit state (variables scattered in code) a problem at scale?
  - What is a state graph and when do you need one?
  - How do you handle state transitions that fail?
  - How does explicit state enable debugging and resumability?
"""

import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import numpy as np
from enum import Enum, auto
from dataclasses import dataclass, field
from typing import Callable
from backend.hybrid_client import client

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")

def load_data(filename):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)

KB = load_data("knowledge_base.json")


# ── State definitions ─────────────────────────────────────────────────────────

class ResearchPhase(Enum):
    PLANNING   = auto()   # decompose question into sub-queries
    SEARCHING  = auto()   # retrieve relevant KB entries
    ANALYZING  = auto()   # synthesize retrieved information
    DRAFTING   = auto()   # generate structured report
    REVIEWING  = auto()   # self-critique and improve
    DONE       = auto()   # final output ready

@dataclass
class ResearchState:
    question:      str
    phase:         ResearchPhase          = ResearchPhase.PLANNING
    sub_queries:   list[str]              = field(default_factory=list)
    retrieved:     list[dict]             = field(default_factory=list)
    analysis:      str                    = ""
    draft:         str                    = ""
    critique:      str                    = ""
    final_report:  str                    = ""
    errors:        list[str]              = field(default_factory=list)
    phase_history: list[str]              = field(default_factory=list)

    def transition(self, new_phase: ResearchPhase):
        self.phase_history.append(f"{self.phase.name} → {new_phase.name}")
        self.phase = new_phase

    def log_error(self, error: str):
        self.errors.append(f"[{self.phase.name}] {error}")


# ── Tool: semantic search ─────────────────────────────────────────────────────

def _cosine(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def search_kb(query: str, top_k: int = 3) -> list[dict]:
    q_vec = client.embed(query).vector
    scored = sorted(
        [(_cosine(q_vec, client.embed(f"{e['title']}: {e['text']}").vector), e) for e in KB],
        reverse=True
    )
    return [e for _, e in scored[:top_k]]


# ── Phase handlers ────────────────────────────────────────────────────────────

def phase_planning(state: ResearchState) -> ResearchState:
    """Decompose the main question into 2-3 focused sub-queries."""
    prompt = (
        f"Decompose this historical research question into 2-3 specific sub-queries "
        f"that can be answered independently. Return one sub-query per line, no numbering.\n\n"
        f"Question: {state.question}"
    )
    result = client.generate(prompt, max_tokens=200)
    sub_queries = [line.strip() for line in result.text.strip().splitlines() if line.strip()]

    if not sub_queries:
        state.log_error("Planning produced no sub-queries; using original question")
        sub_queries = [state.question]

    state.sub_queries = sub_queries
    print(f"  [PLANNING] Decomposed into {len(sub_queries)} sub-queries:")
    for sq in sub_queries:
        print(f"    • {sq}")
    state.transition(ResearchPhase.SEARCHING)
    return state


def phase_searching(state: ResearchState) -> ResearchState:
    """Retrieve KB entries for each sub-query."""
    seen_ids = set()
    for sq in state.sub_queries:
        results = search_kb(sq, top_k=2)
        for entry in results:
            if entry["id"] not in seen_ids:
                state.retrieved.append(entry)
                seen_ids.add(entry["id"])

    print(f"  [SEARCHING] Retrieved {len(state.retrieved)} unique KB entries:")
    for e in state.retrieved:
        print(f"    [{e['id']}] {e['title']}")

    if not state.retrieved:
        state.log_error("No KB entries found; analysis will rely on parametric knowledge")

    state.transition(ResearchPhase.ANALYZING)
    return state


def phase_analyzing(state: ResearchState) -> ResearchState:
    """Synthesize retrieved content into a coherent analysis."""
    context = "\n\n".join(
        f"[Source: {e['title']}]\n{e['text']}" for e in state.retrieved
    ) or "(No sources retrieved — using model knowledge)"

    prompt = (
        f"Based on the following sources, analyze and synthesize an answer to:\n"
        f"'{state.question}'\n\n"
        f"SOURCES:\n{context}\n\n"
        f"Provide a structured analysis covering: main causes/factors, key timeline, "
        f"consequences, and historical significance. Cite sources by title."
    )
    result = client.generate(prompt, max_tokens=600)
    state.analysis = result.text

    print(f"  [ANALYZING] Synthesis complete ({len(state.analysis)} chars)")
    state.transition(ResearchPhase.DRAFTING)
    return state


def phase_drafting(state: ResearchState) -> ResearchState:
    """Convert analysis into a well-structured historical report."""
    prompt = (
        f"Convert this historical analysis into a structured report with:\n"
        f"- A one-sentence executive summary\n"
        f"- 3-4 key findings as bullet points\n"
        f"- A 2-sentence conclusion\n\n"
        f"ANALYSIS:\n{state.analysis}"
    )
    result = client.generate(prompt, max_tokens=500)
    state.draft = result.text

    print(f"  [DRAFTING] Report drafted ({len(state.draft)} chars)")
    state.transition(ResearchPhase.REVIEWING)
    return state


def phase_reviewing(state: ResearchState) -> ResearchState:
    """Self-critique the draft and produce an improved final version."""
    prompt = (
        f"Review this historical report for:\n"
        f"1. Factual accuracy (flag any likely errors)\n"
        f"2. Missing important context\n"
        f"3. Unsupported claims\n\n"
        f"Report:\n{state.draft}\n\n"
        f"Provide: (a) critique in 2 sentences, (b) improved final version."
    )
    result = client.generate(prompt, max_tokens=600)
    text   = result.text

    # Split critique from improved version
    parts = text.split("improved final version", 1)
    if len(parts) == 2:
        state.critique     = parts[0].strip()
        state.final_report = parts[1].strip().lstrip(":").strip()
    else:
        state.critique     = "Review complete."
        state.final_report = state.draft

    print(f"  [REVIEWING] Self-critique applied")
    print(f"  Critique: {state.critique[:120]}...")
    state.transition(ResearchPhase.DONE)
    return state


# ── State machine runner ──────────────────────────────────────────────────────

PHASE_HANDLERS: dict[ResearchPhase, Callable] = {
    ResearchPhase.PLANNING:  phase_planning,
    ResearchPhase.SEARCHING: phase_searching,
    ResearchPhase.ANALYZING: phase_analyzing,
    ResearchPhase.DRAFTING:  phase_drafting,
    ResearchPhase.REVIEWING: phase_reviewing,
}

def run_research_agent(question: str, start_phase: ResearchPhase = ResearchPhase.PLANNING) -> ResearchState:
    """Run the full research state machine."""
    state = ResearchState(question=question, phase=start_phase)
    print(f"\nQuestion: {question}")
    print(f"Starting phase: {start_phase.name}\n")

    while state.phase != ResearchPhase.DONE:
        handler = PHASE_HANDLERS.get(state.phase)
        if not handler:
            state.log_error(f"No handler for phase {state.phase.name}")
            break
        try:
            state = handler(state)
        except Exception as e:
            state.log_error(str(e))
            # Skip to next phase on error rather than crashing
            next_phases = list(ResearchPhase)
            idx = next_phases.index(state.phase)
            if idx + 1 < len(next_phases):
                state.transition(next_phases[idx + 1])
            else:
                break

    return state


def render_state_report(state: ResearchState) -> str:
    lines = [
        f"{'='*60}",
        f"RESEARCH REPORT",
        f"Question: {state.question}",
        f"{'='*60}",
        f"\nPhase history: {' → '.join(h.split(' → ')[1] for h in state.phase_history)}",
        f"Sources used: {[e['id'] for e in state.retrieved]}",
        f"Sub-queries: {len(state.sub_queries)}",
        f"Errors: {state.errors or 'none'}",
        f"\n{'-'*40}",
        f"FINAL REPORT:\n{state.final_report}",
    ]
    return "\n".join(lines)


# ── Resume from a specific phase (demonstrating state resumability) ───────────

def resume_from_phase(state: ResearchState, from_phase: ResearchPhase) -> ResearchState:
    """Resume a research task from a specific phase (e.g., after a fix)."""
    print(f"Resuming from phase: {from_phase.name}")
    state.transition(from_phase)
    while state.phase != ResearchPhase.DONE:
        handler = PHASE_HANDLERS.get(state.phase)
        if handler:
            state = handler(state)
        else:
            break
    return state


# ── Main ──────────────────────────────────────────────────────────────────────

RESEARCH_QUESTIONS = [
    "What were the long-term consequences of the Mongol invasions on Eurasian trade and civilization?",
    "How did the Industrial Revolution change the balance of global power between 1760 and 1900?",
]

def main():
    print(f"Provider: {client.status()['active_provider']}\n")

    # Full pipeline run
    state = run_research_agent(RESEARCH_QUESTIONS[0])
    print("\n" + render_state_report(state))

    # Demonstrate phase skipping (start from ANALYZING with pre-set sub-queries)
    print("\n=== RESUME FROM ANALYZING ===")
    partial_state = ResearchState(
        question  = RESEARCH_QUESTIONS[1],
        phase     = ResearchPhase.SEARCHING,
        sub_queries = [
            "How did steam power change industrial production?",
            "Which nations industrialized first and why?",
        ]
    )
    partial_state = phase_searching(partial_state)
    partial_state = phase_analyzing(partial_state)
    partial_state = phase_drafting(partial_state)
    partial_state = phase_reviewing(partial_state)
    print(f"\n{partial_state.final_report[:400]}")


if __name__ == "__main__":
    main()
