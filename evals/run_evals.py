"""
EVALS — Cross-level evaluation runner
Introduced at L2; run at every level to detect regressions.

Usage:
  python evals/run_evals.py             # run all evals
  python evals/run_evals.py --l1        # L1 retrieval only
  python evals/run_evals.py --l2        # L2 structured only
  python evals/run_evals.py --compare   # diff current vs baseline

Output:
  evals/l1_retrieval_baseline.json
  evals/l2_structured_accuracy.json
"""

import sys, os, json, importlib.util, argparse
from datetime import datetime, timezone
from dataclasses import dataclass, field, asdict

ROOT      = os.path.join(os.path.dirname(__file__), "..")
EVALS_DIR = os.path.dirname(__file__)
sys.path.insert(0, ROOT)

from backend.hybrid_client import client


# ── Module loader (handles digit-prefix directories) ──────────────────────────

def _load(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── Shared helpers ─────────────────────────────────────────────────────────────

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def _load_data(filename: str):
    with open(os.path.join(ROOT, "data", filename)) as f:
        return json.load(f)

def _write(filename: str, data: dict):
    path = os.path.join(EVALS_DIR, filename)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  Written → {path}")


# ── L1: Retrieval baseline ─────────────────────────────────────────────────────

def run_l1_retrieval() -> dict:
    """
    Re-run the L1 RAG pipeline evaluation and record baseline metrics.
    Uses: data/knowledge_base.json, data/test_questions.json
    Returns the full result dict (also written to l1_retrieval_baseline.json).
    """
    print("\n=== L1 RETRIEVAL EVAL ===")
    rag  = _load("Level1_Fundamentals/07_statistical_inference/rag_pipeline.py", "rag_pipeline")
    KB   = _load_data("knowledge_base.json")
    TEST = _load_data("test_questions.json")

    index   = rag.build_index(KB)
    top_k   = 3
    results = []

    p_scores, r_scores, rr_scores = [], [], []

    for q in TEST:
        question     = q["question"]
        relevant_ids = q["relevant_ids"]
        retrieved    = rag.retrieve(question, index, top_k=top_k)
        ret_ids      = [e.id for e, _ in retrieved]
        scores       = [round(s, 4) for _, s in retrieved]

        p  = rag.precision_at_k(ret_ids, relevant_ids, top_k)
        r  = rag.recall_at_k(ret_ids, relevant_ids, top_k)
        rr = rag.reciprocal_rank(ret_ids, relevant_ids)

        p_scores.append(p)
        r_scores.append(r)
        rr_scores.append(rr)

        results.append({
            "question":      question,
            "relevant_ids":  relevant_ids,
            "retrieved_ids": ret_ids,
            "scores":        scores,
            "precision_at_k": round(p, 4),
            "recall_at_k":    round(r, 4),
            "reciprocal_rank": round(rr, 4),
        })
        print(f"  P@{top_k}={p:.2f}  R@{top_k}={r:.2f}  RR={rr:.2f}  [{question[:45]}]")

    n   = len(TEST)
    out = {
        "eval_id":     "l1_retrieval_baseline",
        "description": "L1 RAG pipeline retrieval quality: dense cosine similarity over knowledge_base.json",
        "level":       1,
        "module":      "Level1_Fundamentals/07_statistical_inference/rag_pipeline.py",
        "timestamp":   now_iso(),
        "provider":    client.status()["active_provider"],
        "config": {
            "retrieval":  "dense_cosine",
            "embed_model": "nomic-embed-text",
            "top_k":       top_k,
            "kb_size":     len(KB),
            "n_queries":   n,
        },
        "summary": {
            f"MAP@{top_k}": round(sum(p_scores) / n, 4),
            f"MAR@{top_k}": round(sum(r_scores) / n, 4),
            "MRR":          round(sum(rr_scores) / n, 4),
        },
        "per_query": results,
    }

    print(f"\n  Summary: {out['summary']}")
    _write("l1_retrieval_baseline.json", out)
    return out


# ── L2: Structured output accuracy ─────────────────────────────────────────────

# Test cases: (input_text, expected_partial_fields)
L2_CASES = [
    {
        "id":   "roman_event",
        "type": "HistoricalEvent",
        "text": (
            "The Western Roman Empire fell in 476 CE when the Germanic chieftain Odoacer "
            "deposed the last emperor Romulus Augustulus. Causes included military overextension, "
            "economic decline, political instability, and Germanic invasions. The fall ended "
            "ancient Rome and began the medieval period in Western Europe."
        ),
        "expected": {
            "name_contains":    ["roman", "rome", "western"],
            "era":              "ancient",
            "region_contains":  ["europe"],
            "causes_min_len":   2,
            "effects_min_len":  1,
        },
    },
    {
        "id":   "black_death_event",
        "type": "HistoricalEvent",
        "text": (
            "The Black Death (1347-1351) was a bubonic plague pandemic that killed 30-60% "
            "of Europe's population. Spread via fleas on rats along trade routes from Central Asia. "
            "It caused massive labor shortages, accelerated the end of feudalism, triggered "
            "religious upheaval, and fundamentally reshaped European society."
        ),
        "expected": {
            "name_contains":    ["black death", "plague"],
            "era":              "medieval",
            "region_contains":  ["europe"],
            "causes_min_len":   2,
            "effects_min_len":  2,
        },
    },
    {
        "id":   "roman_empire",
        "type": "Empire",
        "text": (
            "The Roman Empire at its peak controlled 5 million km2 from Britain to Mesopotamia. "
            "Founded in 27 BCE when Augustus became the first emperor. The Western Empire "
            "collapsed in 476 CE; the Eastern Empire (Byzantine) lasted until 1453 CE. "
            "Governed by emperors with support of the Senate. Major achievements include "
            "Roman law, engineering, and the Pax Romana."
        ),
        "expected": {
            "name_contains":    ["roman"],
            "founding_date_contains": ["27", "bce"],
            "peak_territory_positive": True,
            "achievements_min_len":    2,
        },
    },
    {
        "id":   "genghis_figure",
        "type": "HistoricalFigure",
        "text": (
            "Genghis Khan (c.1162-1227) was the founder and first Great Khan of the Mongol Empire. "
            "Born Temüjin, he united the Mongol tribes by 1206 and launched military campaigns "
            "across Asia and Eastern Europe. His empire became the largest contiguous land empire "
            "in history. His legacy includes the Pax Mongolica, promotion of trade, and the "
            "destruction of major civilizations."
        ),
        "expected": {
            "name_contains":    ["genghis", "khan", "temüjin"],
            "civilization_contains": ["mongol"],
            "actions_min_len":  2,
        },
    },
]


def _score_event(obj, expected: dict) -> dict:
    """Score a HistoricalEvent extraction against partial expected fields."""
    scores = {}

    name_lower = obj.name.lower() if obj.name else ""
    scores["name_match"]    = any(k in name_lower for k in expected.get("name_contains", []))
    era_str = obj.era.value if hasattr(obj.era, "value") else str(obj.era)
    scores["era_match"] = era_str.lower() == expected.get("era", era_str).lower()
    region_lower            = (obj.region or "").lower()
    scores["region_match"]  = any(k in region_lower for k in expected.get("region_contains", []))
    scores["causes_ok"]     = len(obj.causes or []) >= expected.get("causes_min_len", 0)
    scores["effects_ok"]    = len(obj.effects or []) >= expected.get("effects_min_len", 0)
    scores["date_filled"]   = bool(obj.date)
    scores["significance_filled"] = bool(obj.significance)

    all_fields   = [obj.name, obj.date, obj.era, obj.region, obj.significance]
    filled       = sum(1 for f in all_fields if f)
    list_fields  = [obj.causes, obj.effects, getattr(obj, "key_figures", None)]
    list_filled  = sum(1 for f in list_fields if f and len(f) > 0)

    scores["field_coverage"] = round(filled / len(all_fields), 3)
    scores["list_coverage"]  = round(list_filled / len(list_fields), 3)
    return scores


def _score_empire(obj, expected: dict) -> dict:
    scores = {}
    name_lower = (obj.name or "").lower()
    scores["name_match"] = any(k in name_lower for k in expected.get("name_contains", []))
    fd_lower = (obj.founding_date or "").lower()
    scores["founding_date_match"] = all(
        k in fd_lower for k in expected.get("founding_date_contains", [])
    ) if expected.get("founding_date_contains") else True
    scores["territory_ok"] = (obj.peak_territory_km2 or 0) > 0 if expected.get("peak_territory_positive") else True
    scores["achievements_ok"] = len(obj.major_achievements or []) >= expected.get("achievements_min_len", 0)

    all_fields  = [obj.name, obj.founding_date, obj.capital, obj.government_type]
    filled      = sum(1 for f in all_fields if f)
    list_fields = [obj.major_achievements, obj.collapse_reasons]
    list_filled = sum(1 for f in list_fields if f and len(f) > 0)

    scores["field_coverage"] = round(filled / len(all_fields), 3)
    scores["list_coverage"]  = round(list_filled / len(list_fields), 3)
    return scores


def _score_figure(obj, expected: dict) -> dict:
    scores = {}
    name_lower = (obj.name or "").lower()
    scores["name_match"] = any(k in name_lower for k in expected.get("name_contains", []))
    civ_lower = (obj.civilization or "").lower()
    scores["civilization_match"] = any(k in civ_lower for k in expected.get("civilization_contains", []))
    scores["actions_ok"] = len(obj.key_actions or []) >= expected.get("actions_min_len", 0)

    all_fields  = [obj.name, obj.civilization, obj.role, obj.legacy]
    filled      = sum(1 for f in all_fields if f)
    list_fields = [obj.key_actions]
    list_filled = sum(1 for f in list_fields if f and len(f) > 0)

    scores["field_coverage"] = round(filled / len(all_fields), 3)
    scores["list_coverage"]  = round(list_filled / len(list_fields), 3)
    return scores


def run_l2_structured() -> dict:
    """
    Run structured output extraction on test cases and measure field-level accuracy.
    Uses instructor + Anthropic API (requires ANTHROPIC_API_KEY).
    Returns the full result dict (also written to l2_structured_accuracy.json).
    """
    print("\n=== L2 STRUCTURED OUTPUT EVAL ===")

    import anthropic, instructor
    from backend.schemas import HistoricalEvent, Empire, HistoricalFigure

    _raw   = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY", ""))
    sc     = instructor.from_anthropic(_raw)
    MODEL  = "claude-haiku-4-5-20251001"

    extractor_map = {
        "HistoricalEvent": (
            HistoricalEvent,
            "Extract a HistoricalEvent. Include: name, date, era (ancient/medieval/early_modern/modern), "
            "region, causes (list), effects (list), key_figures (list), significance.",
            _score_event,
        ),
        "Empire": (
            Empire,
            "Extract Empire data. Include: name, founding_date, collapse_date, capital, "
            "peak_territory_km2 (km², estimate if mentioned), government_type, "
            "major_achievements (list), collapse_reasons (list).",
            _score_empire,
        ),
        "HistoricalFigure": (
            HistoricalFigure,
            "Extract a HistoricalFigure. Include: name, birth_date, death_date, civilization, "
            "role, key_actions (list), legacy.",
            _score_figure,
        ),
    }

    per_case = []
    all_field_coverages = []
    all_list_coverages  = []
    all_content_scores  = []
    schema_compliance   = 0

    for case in L2_CASES:
        schema_model, instr, scorer = extractor_map[case["type"]]
        prompt = f"{instr}\n\nText: {case['text']}"
        error  = None
        obj    = None

        try:
            obj = sc.messages.create(
                model=MODEL, max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
                response_model=schema_model,
            )
            schema_compliance += 1
            scores = scorer(obj, case["expected"])
        except Exception as e:
            error  = str(e)
            scores = {"field_coverage": 0.0, "list_coverage": 0.0}

        field_cov = scores.get("field_coverage", 0.0)
        list_cov  = scores.get("list_coverage", 0.0)
        content   = round(sum(v for k, v in scores.items()
                              if k not in ("field_coverage", "list_coverage") and isinstance(v, (int, float)))
                          / max(len([k for k in scores if k not in ("field_coverage", "list_coverage")]), 1), 3)

        all_field_coverages.append(field_cov)
        all_list_coverages.append(list_cov)
        all_content_scores.append(content)

        result = {
            "id":         case["id"],
            "type":       case["type"],
            "scores":     scores,
            "field_coverage": field_cov,
            "list_coverage":  list_cov,
            "content_accuracy": content,
            "error":      error,
        }
        per_case.append(result)
        status = "✓" if not error else "✗"
        print(f"  {status} [{case['id']:<20}] coverage={field_cov:.2f}  list={list_cov:.2f}  content={content:.2f}")

    n   = len(L2_CASES)
    out = {
        "eval_id":     "l2_structured_accuracy",
        "description": "L2 instructor+Pydantic extraction quality: field coverage, list completeness, content accuracy",
        "level":       2,
        "module":      "Level2_ModelControl/02_structured_outputs/structured_outputs.py",
        "timestamp":   now_iso(),
        "provider":    "anthropic",
        "config": {
            "model":        MODEL,
            "library":      "instructor",
            "n_cases":      n,
            "schema_types": list(set(c["type"] for c in L2_CASES)),
        },
        "summary": {
            "schema_compliance_rate": round(schema_compliance / n, 4),
            "mean_field_coverage":    round(sum(all_field_coverages) / n, 4),
            "mean_list_coverage":     round(sum(all_list_coverages) / n, 4),
            "mean_content_accuracy":  round(sum(all_content_scores) / n, 4),
        },
        "per_case": per_case,
    }

    print(f"\n  Summary: {out['summary']}")
    _write("l2_structured_accuracy.json", out)
    return out


# ── Compare current vs baseline ────────────────────────────────────────────────

def compare(filename: str, current: dict):
    """Load the existing baseline and diff summary metrics."""
    path = os.path.join(EVALS_DIR, filename)
    if not os.path.exists(path):
        print(f"  No baseline at {path}")
        return

    with open(path) as f:
        baseline = json.load(f)

    b_sum = baseline.get("summary", {})
    c_sum = current.get("summary", {})

    print(f"\n=== DIFF: {filename} ===")
    print(f"  Baseline  ({baseline.get('timestamp', '?')[:10]})")
    print(f"  Current   ({current.get('timestamp', '?')[:10]})")
    print()

    all_keys = set(b_sum) | set(c_sum)
    for k in sorted(all_keys):
        b, c = b_sum.get(k, 0.0), c_sum.get(k, 0.0)
        delta = c - b
        arrow = "▲" if delta > 0.005 else ("▼" if delta < -0.005 else "─")
        flag  = " ⚠️" if delta < -0.05 else ""
        print(f"  {k:<25} baseline={b:.4f}  current={c:.4f}  {arrow}{abs(delta):.4f}{flag}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run AI Engineering evaluations")
    parser.add_argument("--l1",      action="store_true", help="L1 retrieval eval only")
    parser.add_argument("--l2",      action="store_true", help="L2 structured eval only")
    parser.add_argument("--compare", action="store_true", help="Diff current vs saved baseline")
    args = parser.parse_args()

    run_all = not (args.l1 or args.l2)

    if args.l1 or run_all:
        result = run_l1_retrieval()
        if args.compare:
            compare("l1_retrieval_baseline.json", result)

    if args.l2 or run_all:
        result = run_l2_structured()
        if args.compare:
            compare("l2_structured_accuracy.json", result)

    print("\nDone.")


if __name__ == "__main__":
    main()
