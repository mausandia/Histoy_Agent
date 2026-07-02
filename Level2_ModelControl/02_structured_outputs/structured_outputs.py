"""
MODULE 2.02 — Structured Outputs
Concept: Force LLM output to conform to a Pydantic schema using `instructor`.
Domain:  Extract typed historical entities from unstructured text.

Key questions:
  - How do you guarantee JSON schema compliance from an LLM?
  - What is instructor and how does it patch the Anthropic client?
  - How do validation errors and retries work?
  - When is structured output better than prompt engineering alone?
"""

import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import anthropic
import instructor
from pydantic import ValidationError

from backend.schemas import (
    HistoricalEvent, Empire, HistoricalFigure,
    CausalityChain, CivilizationComparison,
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")

def load_data(filename):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)


# Patch Anthropic client with instructor for structured outputs
_raw_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY", ""))
structured_client = instructor.from_anthropic(_raw_client)

MODEL = "claude-haiku-4-5-20251001"


# ── Extraction functions ──────────────────────────────────────────────────────

def extract_historical_event(text: str) -> HistoricalEvent:
    """Extract a structured HistoricalEvent from raw historical text."""
    return structured_client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{
            "role": "user",
            "content": (
                f"Extract a structured historical event from the following text.\n"
                f"Identify: name, date, era (ancient/medieval/early_modern/modern), "
                f"region, causes (list), effects (list), key figures, and significance.\n\n"
                f"Text: {text}"
            ),
        }],
        response_model=HistoricalEvent,
    )


def extract_empire(text: str) -> Empire:
    """Extract structured Empire data from descriptive text."""
    return structured_client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{
            "role": "user",
            "content": (
                f"Extract structured empire information from this text.\n"
                f"Include: name, founding_date, collapse_date (if applicable), capital, "
                f"peak_territory_km2 (estimate if mentioned), government_type, "
                f"major_achievements (list), collapse_reasons (list if applicable).\n\n"
                f"Text: {text}"
            ),
        }],
        response_model=Empire,
    )


def extract_historical_figure(text: str) -> HistoricalFigure:
    """Extract a structured HistoricalFigure from biographical text."""
    return structured_client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{
            "role": "user",
            "content": (
                f"Extract structured information about a historical figure from this text.\n"
                f"Include: name, birth_date, death_date, civilization, role, key_actions (list), legacy.\n\n"
                f"Text: {text}"
            ),
        }],
        response_model=HistoricalFigure,
    )


def build_causality_chain(question: str) -> CausalityChain:
    """Build a structured causality chain for a historical transition."""
    return structured_client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{
            "role": "user",
            "content": (
                f"Analyze this historical question and produce a structured causality chain.\n"
                f"Identify the trigger event, 3-5 intermediate steps, the final outcome, "
                f"approximate time span, and your confidence (0.0-1.0).\n\n"
                f"Question: {question}"
            ),
        }],
        response_model=CausalityChain,
    )


def compare_civilizations(civ_a: str, civ_b: str) -> CivilizationComparison:
    """Structured comparison of two civilizations."""
    return structured_client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{
            "role": "user",
            "content": (
                f"Compare '{civ_a}' and '{civ_b}' as historical civilizations.\n"
                f"List their similarities, key differences, shared influences, "
                f"and provide a one-sentence synthesis verdict."
            ),
        }],
        response_model=CivilizationComparison,
    )


# ── Batch extraction from knowledge base ─────────────────────────────────────

def extract_all_events_from_kb() -> list[HistoricalEvent]:
    """Extract structured HistoricalEvent from each KB entry and save results."""
    kb = load_data("knowledge_base.json")
    results = []
    for entry in kb:
        print(f"  Extracting: [{entry['id']}] {entry['title']}...")
        try:
            event = extract_historical_event(entry["text"])
            results.append(event)
            print(f"    → {event.name} ({event.date}) — {event.era.value}")
        except (ValidationError, Exception) as e:
            print(f"    ✗ Failed: {e}")
    return results


def save_structured_events(events: list[HistoricalEvent]):
    """Persist structured events to data/ for use by higher levels."""
    path = os.path.join(DATA_DIR, "structured_events.json")
    with open(path, "w") as f:
        json.dump([e.model_dump() for e in events], f, indent=2)
    print(f"Saved {len(events)} structured events → {path}")


# ── Validation demo ───────────────────────────────────────────────────────────

def demonstrate_validation():
    """Show what happens when the model returns invalid data — instructor retries."""
    print("\n=== VALIDATION DEMO ===")
    ambiguous_text = "Something happened in Rome a long time ago that changed things."
    print(f"Ambiguous input: '{ambiguous_text}'")
    print("instructor will retry if the model output fails Pydantic validation...")
    try:
        event = extract_historical_event(ambiguous_text)
        print(f"Extracted (with guesses): {event.model_dump_json(indent=2)}")
    except Exception as e:
        print(f"Extraction failed after retries: {type(e).__name__}: {e}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=== 1. EXTRACT HISTORICAL EVENT ===")
    text = """
    The fall of the Western Roman Empire in 476 CE marked the end of classical antiquity.
    Romulus Augustulus, the last emperor, was deposed by Odoacer, a Germanic chieftain.
    Causes included military overextension, economic collapse, and sustained barbarian pressure.
    The collapse ended Roman law and Latin administration in the West, ushering in the Middle Ages.
    """
    event = extract_historical_event(text)
    print(event.model_dump_json(indent=2))

    print("\n=== 2. EXTRACT EMPIRE ===")
    text = """
    The Mongol Empire, founded by Genghis Khan in 1206, became the largest contiguous land empire
    in history — covering 24 million km² at its peak under Kublai Khan around 1279.
    Governed by a military aristocracy, it established the Pax Mongolica enabling Silk Road trade.
    It fragmented after 1294 due to succession disputes, cultural assimilation, and the Black Death.
    """
    empire = extract_empire(text)
    print(empire.model_dump_json(indent=2))

    print("\n=== 3. CAUSALITY CHAIN ===")
    chain = build_causality_chain(
        "How did the assassination of Julius Caesar lead to the Roman Empire?"
    )
    print(f"Trigger: {chain.trigger_event}")
    for i, step in enumerate(chain.intermediate_steps, 1):
        print(f"  Step {i}: {step}")
    print(f"Outcome: {chain.final_outcome}")
    print(f"Time span: {chain.time_span} | Confidence: {chain.confidence}")

    print("\n=== 4. CIVILIZATION COMPARISON ===")
    comparison = compare_civilizations("Roman Empire", "Han Dynasty")
    print(f"Similarities: {comparison.similarities}")
    print(f"Differences : {comparison.differences}")
    print(f"Verdict     : {comparison.verdict}")

    print("\n=== 5. BATCH EXTRACTION FROM KB ===")
    events = extract_all_events_from_kb()
    save_structured_events(events)

    demonstrate_validation()


if __name__ == "__main__":
    main()
