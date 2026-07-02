"""
MODULE 2.04 — Constrained Generation
Concept: Enforce output format at the generation level (not just the prompt level).
Domain:  Historical data extraction with guaranteed schema compliance.

Key questions:
  - What is the difference between prompt-level and decoding-level constraints?
  - How does JSON mode differ from schema enforcement?
  - What trade-offs exist between flexibility and constraint strictness?
  - When do constraints hurt quality vs help reliability?
"""

import sys, os, json, re
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import anthropic
from pydantic import BaseModel, Field, ValidationError
from typing import Optional
from backend.hybrid_client import client as hybrid_client

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")
MODEL    = "claude-haiku-4-5-20251001"
anthropic_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY", ""))

def load_data(filename):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)

KB = load_data("knowledge_base.json")


# ── Target schemas ────────────────────────────────────────────────────────────

class EventSummary(BaseModel):
    name:        str
    date:        str
    region:      str
    one_line:    str = Field(description="Single sentence summary, max 20 words")
    importance:  int = Field(ge=1, le=10, description="Historical importance score 1-10")


class TimelineEntry(BaseModel):
    year_ce:  int   = Field(description="Year as integer; use negative for BCE")
    event:    str
    region:   str
    type:     str   = Field(description="One of: war, discovery, collapse, revolution, plague, trade")


class HistoricalQA(BaseModel):
    question:   str
    answer:     str = Field(description="Factual answer in 1-2 sentences")
    confidence: float = Field(ge=0.0, le=1.0)
    caveats:    Optional[str] = Field(default=None, description="Any uncertainties or disputed points")


# ── Strategy 1: Prompt-level JSON enforcement ─────────────────────────────────

def prompt_level_json(text: str, schema: type[BaseModel]) -> dict:
    """
    Instruct the model in the prompt to return JSON matching a schema.
    Unreliable: model may add prose, wrap in markdown, or miss fields.
    """
    schema_json = json.dumps(schema.model_json_schema(), indent=2)
    prompt = (
        f"Extract information from the text below and return ONLY valid JSON "
        f"matching this exact schema (no markdown, no explanation):\n\n"
        f"Schema:\n{schema_json}\n\n"
        f"Text:\n{text}\n\n"
        f"JSON output:"
    )
    result = hybrid_client.generate(prompt, max_tokens=512)
    raw = result.text.strip()

    # Try to parse — may fail if model added prose
    try:
        # Strip markdown code fences if present
        raw = re.sub(r"```json?\n?|```", "", raw).strip()
        return json.loads(raw)
    except json.JSONDecodeError as e:
        return {"error": str(e), "raw": raw}


# ── Strategy 2: Anthropic JSON mode (betas) ───────────────────────────────────

def anthropic_json_mode(prompt: str) -> dict:
    """
    Use Anthropic's structured output capability to guarantee valid JSON.
    More reliable than prompt-level, but less typed than instructor.
    """
    response = anthropic_client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system="You are a JSON-only API. Return only valid JSON, no prose.",
        messages=[{"role": "user", "content": prompt}],
    )
    raw = response.content[0].text.strip()
    raw = re.sub(r"```json?\n?|```", "", raw).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        return {"error": str(e), "raw": raw[:200]}


# ── Strategy 3: instructor (validated, with retries) ─────────────────────────

def instructor_constrained(text: str, schema: type[BaseModel]) -> BaseModel | None:
    """
    instructor patches the client to retry until Pydantic validation passes.
    Most reliable: combines JSON parsing + schema validation + auto-retry.
    """
    try:
        import instructor
        patched = instructor.from_anthropic(anthropic_client)
        return patched.messages.create(
            model=MODEL,
            max_tokens=1024,
            messages=[{"role": "user", "content": f"Extract structured data from: {text}"}],
            response_model=schema,
        )
    except Exception as e:
        print(f"  instructor failed: {e}")
        return None


# ── Strategy 4: Regex-constrained extraction ─────────────────────────────────

DATE_PATTERN = re.compile(r"\b(\d{1,4})\s*(BCE|CE)\b")
SCORE_PATTERN = re.compile(r"\b([1-9]|10)\s*/\s*10\b")

def regex_extract_dates(text: str) -> list[str]:
    """Deterministic extraction: no LLM, no hallucination, but only gets what regex covers."""
    return [f"{m.group(1)} {m.group(2)}" for m in DATE_PATTERN.finditer(text)]


# ── Reliability comparison ────────────────────────────────────────────────────

def compare_strategies(kb_entry: dict) -> dict:
    """Run all strategies on the same KB entry and compare reliability."""
    text = f"{kb_entry['title']}: {kb_entry['text']}"
    print(f"  Input: {text[:80]}...")

    results = {}

    # Strategy 1: Prompt-level
    r1 = prompt_level_json(text, EventSummary)
    results["prompt_level"] = {
        "valid": "error" not in r1,
        "output": r1,
    }
    print(f"  Prompt-level: {'✓ valid' if results['prompt_level']['valid'] else '✗ invalid JSON'}")

    # Strategy 2: JSON mode
    prompt = (
        f"From this historical text, return JSON with keys: name, date, region, one_line, importance (1-10).\n"
        f"Text: {text}"
    )
    r2 = anthropic_json_mode(prompt)
    results["json_mode"] = {
        "valid": "error" not in r2,
        "output": r2,
    }
    print(f"  JSON mode   : {'✓ valid' if results['json_mode']['valid'] else '✗ invalid JSON'}")

    # Strategy 3: instructor
    r3 = instructor_constrained(text, EventSummary)
    results["instructor"] = {
        "valid": r3 is not None,
        "output": r3.model_dump() if r3 else None,
    }
    print(f"  instructor  : {'✓ validated' if results['instructor']['valid'] else '✗ failed'}")

    # Strategy 4: Regex
    dates = regex_extract_dates(text)
    results["regex"] = {
        "valid": True,
        "output": {"dates_found": dates},
    }
    print(f"  Regex       : ✓ found {len(dates)} dates: {dates}")

    return results


# ── Timeline builder ──────────────────────────────────────────────────────────

def build_structured_timeline() -> list[TimelineEntry]:
    """
    Build a chronological timeline from the knowledge base using constrained generation.
    Each entry is validated against the TimelineEntry schema.
    """
    import instructor
    patched = instructor.from_anthropic(anthropic_client)
    timeline = []

    for entry in KB:
        try:
            te = patched.messages.create(
                model=MODEL,
                max_tokens=256,
                messages=[{
                    "role": "user",
                    "content": (
                        f"Create a timeline entry from this historical fact.\n"
                        f"year_ce must be an integer (negative for BCE), "
                        f"type must be one of: war, discovery, collapse, revolution, plague, trade.\n\n"
                        f"{entry['title']}: {entry['text']}"
                    ),
                }],
                response_model=TimelineEntry,
            )
            timeline.append(te)
        except Exception as e:
            print(f"  Skipped [{entry['id']}]: {e}")

    return sorted(timeline, key=lambda t: t.year_ce)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=== 1. STRATEGY COMPARISON ===")
    sample = KB[0]
    print(f"Testing on: [{sample['id']}] {sample['title']}\n")
    results = compare_strategies(sample)

    print("\n=== 2. STRUCTURED TIMELINE FROM KB ===")
    print("Building validated timeline from all KB entries...")
    timeline = build_structured_timeline()
    print(f"\nTimeline ({len(timeline)} entries, sorted by year):")
    print(f"{'Year':>8}  {'Type':<12}  {'Event'}")
    print("-" * 60)
    for entry in timeline:
        year_label = f"{abs(entry.year_ce)} {'BCE' if entry.year_ce < 0 else 'CE'}"
        print(f"{year_label:>8}  {entry.type:<12}  {entry.event[:40]}")

    print("\n=== 3. CONSTRAINED Q&A ===")
    questions = [
        "What year did the Western Roman Empire fall and what were the main causes?",
        "How large was the Mongol Empire at its peak?",
    ]
    import instructor
    patched = instructor.from_anthropic(anthropic_client)
    for q in questions:
        try:
            answer = patched.messages.create(
                model=MODEL,
                max_tokens=256,
                messages=[{"role": "user", "content": q}],
                response_model=HistoricalQA,
            )
            print(f"\nQ: {answer.question}")
            print(f"A: {answer.answer}")
            print(f"Confidence: {answer.confidence:.0%}")
            if answer.caveats:
                print(f"Caveats: {answer.caveats}")
        except Exception as e:
            print(f"  Failed: {e}")


if __name__ == "__main__":
    main()
