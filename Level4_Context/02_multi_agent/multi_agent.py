"""
MODULE 4.02 — Multi-Agent Orchestration
Concept: Complex tasks benefit from specialized agents working as a team.
         An orchestrator delegates sub-tasks; specialists execute them.

Agent roles:
  - Orchestrator: decomposes the task, routes sub-tasks, aggregates results
  - Searcher:     retrieves relevant KB entries (tool: semantic search)
  - Analyst:      synthesizes retrieved information into structured analysis
  - Writer:       converts analysis into a well-structured report
  - Critic:       reviews the report and flags weaknesses

Patterns:
  - Sequential delegation:   O → Searcher → Analyst → Writer → Critic
  - Parallel fan-out:        O → [Searcher, Fact-checker] simultaneously
  - Hierarchical:            orchestrator delegates to sub-orchestrators

Key questions:
  - When does agent specialization help vs. a single capable agent?
  - How do you prevent agents from contradicting each other?
  - What is the communication overhead cost of multi-agent systems?
"""

import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import numpy as np
from dataclasses import dataclass, field
from typing import Callable
from backend.hybrid_client import client

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")

def load_data(filename):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)

KB = load_data("knowledge_base.json")


# ── Shared utilities ───────────────────────────────────────────────────────────

def _cosine(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def semantic_search(query: str, top_k: int = 3) -> list[dict]:
    q_vec = client.embed(query).vector
    scored = sorted(
        [(_cosine(q_vec, client.embed(f"{e['title']}: {e['text']}").vector), e) for e in KB],
        reverse=True
    )
    return [e for _, e in scored[:top_k]]


# ── Agent definitions ──────────────────────────────────────────────────────────

@dataclass
class AgentMessage:
    sender:  str
    content: str
    metadata: dict = field(default_factory=dict)

@dataclass
class AgentResult:
    agent:      str
    output:     str
    latency_ms: int
    tokens_est: int

@dataclass
class TeamResult:
    question:  str
    messages:  list[AgentMessage] = field(default_factory=list)
    results:   list[AgentResult]  = field(default_factory=list)
    report:    str                 = ""

    def add(self, result: AgentResult, message: str = ""):
        self.results.append(result)
        if message:
            self.messages.append(AgentMessage(sender=result.agent, content=message))

    def render(self) -> str:
        lines = [f"Question: {self.question}", "=" * 50]
        for r in self.results:
            lines.append(f"\n[{r.agent.upper()}] ({r.latency_ms}ms)")
            lines.append(r.output[:300])
        lines.append("\n" + "=" * 50)
        lines.append(f"FINAL REPORT:\n{self.report}")
        return "\n".join(lines)


# ── Specialized agents ─────────────────────────────────────────────────────────

def agent_orchestrator(question: str) -> tuple[list[str], AgentResult]:
    """Decompose the research question into parallel sub-tasks."""
    prompt = (
        f"You are a research orchestrator. Decompose this question into 3 specific "
        f"sub-queries that can be researched independently. Return one per line, no numbering.\n\n"
        f"Question: {question}"
    )
    result  = client.generate(prompt, max_tokens=200)
    queries = [line.strip() for line in result.text.strip().splitlines() if line.strip()]
    return queries, AgentResult("orchestrator", result.text, result.latency_ms, result.tokens_estimated)


def agent_searcher(sub_queries: list[str]) -> tuple[list[dict], AgentResult]:
    """Retrieve relevant KB entries for each sub-query."""
    seen, docs = set(), []
    for q in sub_queries:
        for entry in semantic_search(q, top_k=2):
            if entry["id"] not in seen:
                docs.append(entry)
                seen.add(entry["id"])

    summary = f"Found {len(docs)} sources: {[e['id'] for e in docs]}"
    return docs, AgentResult("searcher", summary, 0, 0)


def agent_analyst(question: str, docs: list[dict]) -> AgentResult:
    """Synthesize retrieved documents into a structured analysis."""
    context = "\n\n".join(f"[{e['title']}]\n{e['text']}" for e in docs)
    prompt  = (
        f"Analyze these historical sources to answer: {question}\n\n"
        f"SOURCES:\n{context}\n\n"
        f"Provide: (1) Main factors, (2) Key timeline events, (3) Causal chain."
    )
    result = client.generate(prompt, max_tokens=500)
    return AgentResult("analyst", result.text, result.latency_ms, result.tokens_estimated)


def agent_writer(question: str, analysis: str) -> AgentResult:
    """Convert analysis into a structured, readable report."""
    prompt = (
        f"Convert this analysis into a concise historical report:\n{analysis}\n\n"
        f"Format:\n"
        f"- One-sentence executive summary\n"
        f"- 3 key findings (bullet points)\n"
        f"- 2-sentence conclusion with modern relevance"
    )
    result = client.generate(prompt, max_tokens=400)
    return AgentResult("writer", result.text, result.latency_ms, result.tokens_estimated)


def agent_critic(report: str) -> AgentResult:
    """Review the report for factual issues and unsupported claims."""
    prompt = (
        f"Review this historical report as a fact-checker:\n{report}\n\n"
        f"Flag: (a) any likely factual errors, (b) unsupported causal claims, "
        f"(c) missing important context. Be specific. 3 sentences max."
    )
    result = client.generate(prompt, max_tokens=200)
    return AgentResult("critic", result.text, result.latency_ms, result.tokens_estimated)


def agent_revisor(report: str, critique: str) -> AgentResult:
    """Apply the critic's feedback to produce a revised final report."""
    prompt = (
        f"Revise this report based on the critique below.\n\n"
        f"REPORT:\n{report}\n\n"
        f"CRITIQUE:\n{critique}\n\n"
        f"Produce the improved final report:"
    )
    result = client.generate(prompt, max_tokens=400)
    return AgentResult("revisor", result.text, result.latency_ms, result.tokens_estimated)


# ── Sequential pipeline ────────────────────────────────────────────────────────

def run_sequential_team(question: str, verbose: bool = True) -> TeamResult:
    """
    Run the full multi-agent pipeline sequentially:
    Orchestrator → Searcher → Analyst → Writer → Critic → Revisor
    """
    team = TeamResult(question=question)

    if verbose:
        print(f"\nQuestion: {question}")

    # 1. Orchestrator decomposes
    sub_queries, orch_r = agent_orchestrator(question)
    team.add(orch_r, f"Decomposed into {len(sub_queries)} sub-queries")
    if verbose:
        print(f"  [Orchestrator] {len(sub_queries)} sub-queries: {sub_queries}")

    # 2. Searcher retrieves
    docs, search_r = agent_searcher(sub_queries)
    team.add(search_r, search_r.output)
    if verbose:
        print(f"  [Searcher] {len(docs)} sources retrieved")

    # 3. Analyst synthesizes
    analyst_r = agent_analyst(question, docs)
    team.add(analyst_r)
    if verbose:
        print(f"  [Analyst] Analysis complete ({len(analyst_r.output)} chars)")

    # 4. Writer drafts report
    writer_r = agent_writer(question, analyst_r.output)
    team.add(writer_r)
    if verbose:
        print(f"  [Writer] Report drafted ({len(writer_r.output)} chars)")

    # 5. Critic reviews
    critic_r = agent_critic(writer_r.output)
    team.add(critic_r)
    if verbose:
        print(f"  [Critic] Critique: {critic_r.output[:80]}...")

    # 6. Revisor applies feedback
    revisor_r = agent_revisor(writer_r.output, critic_r.output)
    team.add(revisor_r)
    team.report = revisor_r.output
    if verbose:
        print(f"  [Revisor] Final report ready")

    return team


# ── Parallel fan-out pattern ───────────────────────────────────────────────────

def run_parallel_perspectives(question: str) -> dict:
    """
    Fan-out: run multiple analyst agents with different historical lenses in parallel.
    Fan-in: synthesize their perspectives into one balanced report.
    """
    lenses = {
        "economic":  "You are an economic historian. Focus on trade, resources, and material factors.",
        "military":  "You are a military historian. Focus on warfare, strategy, and armed conflict.",
        "cultural":  "You are a cultural historian. Focus on religion, values, and social norms.",
        "political": "You are a political historian. Focus on governance, power, and institutions.",
    }

    perspectives = {}
    for lens, system in lenses.items():
        result = client.generate(
            f"In 3 sentences from your perspective: {question}",
            system=system,
            max_tokens=150
        )
        perspectives[lens] = result.text.strip()
        print(f"  [{lens}] {result.latency_ms}ms — {result.text[:60]}...")

    # Fan-in: synthesize
    combined = "\n".join(f"[{k.upper()}]: {v}" for k, v in perspectives.items())
    synthesis = client.generate(
        f"Synthesize these {len(lenses)} historical perspectives into one balanced paragraph:\n\n{combined}",
        max_tokens=250
    )

    return {
        "question":     question,
        "perspectives": perspectives,
        "synthesis":    synthesis.text,
        "total_calls":  len(lenses) + 1,
    }


# ── Single agent baseline (for comparison) ────────────────────────────────────

def run_single_agent(question: str) -> dict:
    """Direct single-agent response, no specialization."""
    result = client.generate(
        question,
        system="You are a comprehensive history researcher. Answer with causes, timeline, and consequences.",
        max_tokens=400,
    )
    return {"answer": result.text, "latency_ms": result.latency_ms, "calls": 1}


# ── Main ──────────────────────────────────────────────────────────────────────

RESEARCH_QUESTIONS = [
    "What caused the fall of the Western Roman Empire, and what were its long-term consequences?",
    "How did the Mongol invasions reshape trade and culture across Eurasia?",
]

def main():
    print(f"Provider: {client.status()['active_provider']}\n")

    # 1. Sequential multi-agent team
    print("=== 1. SEQUENTIAL MULTI-AGENT TEAM ===")
    team = run_sequential_team(RESEARCH_QUESTIONS[0])
    print("\n" + team.render())

    # 2. Parallel perspectives (fan-out)
    print("\n=== 2. PARALLEL PERSPECTIVES (FAN-OUT) ===")
    print(f"Question: {RESEARCH_QUESTIONS[1]}")
    result = run_parallel_perspectives(RESEARCH_QUESTIONS[1])
    print(f"\nSynthesis: {result['synthesis'][:400]}")
    print(f"Total LLM calls: {result['total_calls']}")

    # 3. Comparison vs single agent
    print("\n=== 3. MULTI-AGENT vs SINGLE AGENT ===")
    single = run_single_agent(RESEARCH_QUESTIONS[0])
    total_team_calls = len(team.results)
    print(f"Single agent: 1 call, {single['latency_ms']}ms")
    print(f"Single answer: {single['answer'][:200]}...")
    print(f"\nMulti-agent: {total_team_calls} calls (orchestrator → searcher → analyst → writer → critic → revisor)")
    print(f"Team report: {team.report[:200]}...")


if __name__ == "__main__":
    main()
