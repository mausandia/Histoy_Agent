"""
MODULE 5.04 — Observability
Concept: Production systems are opaque by default. Observability makes
         LLM calls inspectable, cost-trackable, and debuggable.

Pillars of LLM observability:
  - Logging:   record every call (prompt, response, latency, tokens, cost)
  - Tracing:   link related calls into a trace (agent, multi-step, multi-agent)
  - Metrics:   aggregate latency, cost, error rate, token usage
  - Alerting:  flag anomalies (high latency, cost spikes, error bursts)

Key questions:
  - What is the difference between logs and traces?
  - How do you estimate cost without exact token counts?
  - What metric would you alert on first in production?
  - How do you correlate an agent's final answer with every LLM call it made?
"""

import sys, os, json, time, uuid, functools
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from dataclasses import dataclass, field, asdict
from collections import defaultdict
from typing import Callable, Any
from backend.hybrid_client import client

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")
LOG_PATH = os.path.join(DATA_DIR, "llm_traces.jsonl")


# ── Cost estimation ────────────────────────────────────────────────────────────

COST_PER_1K_TOKENS = {
    "claude-haiku-4-5-20251001": {"input": 0.00025, "output": 0.00125},
    "claude-sonnet-4-6":         {"input": 0.003,   "output": 0.015},
    "ollama":                    {"input": 0.0,      "output": 0.0},
}

def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    rates = COST_PER_1K_TOKENS.get(model, COST_PER_1K_TOKENS["ollama"])
    return (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1000


# ── Span: single LLM call ─────────────────────────────────────────────────────

@dataclass
class Span:
    span_id:       str
    trace_id:      str
    parent_id:     str | None
    name:          str
    prompt:        str
    response:      str
    model:         str
    provider:      str
    latency_ms:    int
    input_tokens:  int
    output_tokens: int
    cost_usd:      float
    timestamp:     float
    error:         str | None = None
    metadata:      dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ── Trace: collection of spans for one agent run ──────────────────────────────

@dataclass
class Trace:
    trace_id:  str
    name:      str
    spans:     list[Span] = field(default_factory=list)
    started:   float      = field(default_factory=time.time)
    finished:  float      = 0.0

    def add_span(self, span: Span):
        self.spans.append(span)

    def finish(self):
        self.finished = time.time()

    def total_latency_ms(self) -> int:
        return int((self.finished - self.started) * 1000)

    def total_cost_usd(self) -> float:
        return sum(s.cost_usd for s in self.spans)

    def total_tokens(self) -> dict:
        return {
            "input":  sum(s.input_tokens  for s in self.spans),
            "output": sum(s.output_tokens for s in self.spans),
        }

    def error_count(self) -> int:
        return sum(1 for s in self.spans if s.error)

    def summary(self) -> dict:
        return {
            "trace_id":    self.trace_id,
            "name":        self.name,
            "spans":       len(self.spans),
            "latency_ms":  self.total_latency_ms(),
            "cost_usd":    self.total_cost_usd(),
            "tokens":      self.total_tokens(),
            "errors":      self.error_count(),
        }


# ── Logger: write spans to JSONL ──────────────────────────────────────────────

class SpanLogger:
    """Write spans to a JSONL file for analysis and replay."""

    def __init__(self, path: str = LOG_PATH):
        self.path = path

    def log(self, span: Span):
        with open(self.path, "a") as f:
            f.write(json.dumps(span.to_dict()) + "\n")

    def read_all(self) -> list[dict]:
        if not os.path.exists(self.path):
            return []
        with open(self.path) as f:
            return [json.loads(line) for line in f if line.strip()]

    def clear(self):
        if os.path.exists(self.path):
            os.remove(self.path)


# ── Observable client: wraps HybridClient with tracing ────────────────────────

class ObservableClient:
    """
    Wraps the hybrid client to automatically log every LLM call as a span.
    Drop-in replacement for `client` across all modules.
    """

    def __init__(self, logger: SpanLogger | None = None):
        self._client  = client
        self._logger  = logger or SpanLogger()
        self._trace:  Trace | None = None
        self._parent: str | None   = None

    def start_trace(self, name: str) -> Trace:
        self._trace = Trace(trace_id=str(uuid.uuid4())[:8], name=name)
        return self._trace

    def finish_trace(self) -> Trace | None:
        if self._trace:
            self._trace.finish()
        return self._trace

    def generate(self, prompt: str, system: str = "", max_tokens: int = 300,
                 span_name: str = "generate", **kwargs) -> Any:
        t0     = time.time()
        error  = None
        result = None
        try:
            result = self._client.generate(prompt, system=system, max_tokens=max_tokens, **kwargs)
        except Exception as e:
            error  = str(e)
            raise
        finally:
            latency_ms    = int((time.time() - t0) * 1000)
            input_tokens  = len(prompt.split()) + len(system.split())
            output_tokens = result.tokens_estimated if result else 0
            model         = result.model if result else "unknown"
            provider      = result.provider if result else "unknown"
            cost          = estimate_cost(model, input_tokens, output_tokens)

            span = Span(
                span_id      = str(uuid.uuid4())[:8],
                trace_id     = self._trace.trace_id if self._trace else "no-trace",
                parent_id    = self._parent,
                name         = span_name,
                prompt       = prompt[:200],
                response     = result.text[:200] if result else "",
                model        = model,
                provider     = provider,
                latency_ms   = latency_ms,
                input_tokens = input_tokens,
                output_tokens= output_tokens,
                cost_usd     = cost,
                timestamp    = t0,
                error        = error,
            )
            if self._trace:
                self._trace.add_span(span)
            self._logger.log(span)
        return result

    def embed(self, text: str) -> Any:
        return self._client.embed(text)

    def status(self) -> dict:
        return self._client.status()


# ── Metrics aggregator ─────────────────────────────────────────────────────────

class MetricsAggregator:
    """Compute aggregate metrics from a list of traces."""

    @staticmethod
    def from_traces(traces: list[Trace]) -> dict:
        if not traces:
            return {}
        latencies = [t.total_latency_ms() for t in traces]
        costs     = [t.total_cost_usd()   for t in traces]
        spans     = [len(t.spans)         for t in traces]
        errors    = [t.error_count()      for t in traces]
        return {
            "n_traces":       len(traces),
            "latency_ms":     {"mean": round(sum(latencies)/len(latencies), 1),
                               "p95":  sorted(latencies)[int(len(latencies)*0.95)]},
            "cost_usd":       {"total": round(sum(costs), 6),
                               "mean":  round(sum(costs)/len(costs), 6)},
            "spans_per_trace":round(sum(spans)/len(spans), 1),
            "error_rate":     round(sum(1 for e in errors if e > 0) / len(errors), 3),
        }

    @staticmethod
    def from_log(logger: SpanLogger) -> dict:
        spans_raw = logger.read_all()
        if not spans_raw:
            return {}
        providers = defaultdict(int)
        total_cost = 0.0
        latencies  = []
        for s in spans_raw:
            providers[s.get("provider", "unknown")] += 1
            total_cost += s.get("cost_usd", 0)
            latencies.append(s.get("latency_ms", 0))

        return {
            "total_spans":  len(spans_raw),
            "by_provider":  dict(providers),
            "total_cost":   round(total_cost, 6),
            "mean_latency": round(sum(latencies) / len(latencies), 1) if latencies else 0,
            "p95_latency":  sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0,
        }


# ── Alert rules ────────────────────────────────────────────────────────────────

@dataclass
class AlertRule:
    name:      str
    check:     Callable[[Span], bool]
    message:   Callable[[Span], str]

ALERT_RULES = [
    AlertRule(
        name    = "high_latency",
        check   = lambda s: s.latency_ms > 5000,
        message = lambda s: f"HIGH LATENCY: {s.name} took {s.latency_ms}ms (trace={s.trace_id})",
    ),
    AlertRule(
        name    = "high_cost",
        check   = lambda s: s.cost_usd > 0.01,
        message = lambda s: f"HIGH COST: {s.name} cost ${s.cost_usd:.4f} (trace={s.trace_id})",
    ),
    AlertRule(
        name    = "error",
        check   = lambda s: s.error is not None,
        message = lambda s: f"ERROR in {s.name}: {s.error} (trace={s.trace_id})",
    ),
]

def check_alerts(span: Span) -> list[str]:
    return [rule.message(span) for rule in ALERT_RULES if rule.check(span)]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Provider: {client.status()['active_provider']}\n")

    logger  = SpanLogger()
    logger.clear()
    obs     = ObservableClient(logger)

    # 1. Instrument a multi-step agent
    print("=== 1. TRACED MULTI-STEP AGENT ===")
    traces  = []
    questions = [
        "What caused the fall of the Roman Empire?",
        "How did the Silk Road shape medieval trade?",
    ]

    for q in questions:
        trace = obs.start_trace(f"history_agent: {q[:40]}")
        obs.generate(q, max_tokens=200, span_name="main_answer")
        obs.generate(
            f"Summarize in one sentence: {q}",
            max_tokens=60, span_name="short_summary"
        )
        obs.finish_trace()
        traces.append(trace)
        print(f"  Trace {trace.trace_id}: {len(trace.spans)} spans  "
              f"latency={trace.total_latency_ms()}ms  cost=${trace.total_cost_usd():.5f}")

    # 2. Aggregate metrics
    print("\n=== 2. AGGREGATE METRICS ===")
    agg = MetricsAggregator.from_traces(traces)
    for k, v in agg.items():
        print(f"  {k}: {v}")

    # 3. Log analysis
    print("\n=== 3. LOG ANALYSIS ===")
    log_metrics = MetricsAggregator.from_log(logger)
    print(f"  Total spans  : {log_metrics['total_spans']}")
    print(f"  By provider  : {log_metrics['by_provider']}")
    print(f"  Total cost   : ${log_metrics['total_cost']:.5f}")
    print(f"  Mean latency : {log_metrics['mean_latency']}ms")
    print(f"  P95 latency  : {log_metrics['p95_latency']}ms")

    # 4. Cost breakdown
    print("\n=== 4. COST BREAKDOWN ===")
    spans_raw = logger.read_all()
    by_span_name = defaultdict(float)
    for s in spans_raw:
        by_span_name[s["name"]] += s["cost_usd"]
    for name, cost in sorted(by_span_name.items(), key=lambda x: -x[1]):
        print(f"  {name:<20}: ${cost:.5f}")

    # 5. Alert check
    print("\n=== 5. ALERT CHECK ===")
    all_spans = [Span(**s) for s in spans_raw]
    triggered = [msg for span in all_spans for msg in check_alerts(span)]
    if triggered:
        for msg in triggered:
            print(f"  ⚠️  {msg}")
    else:
        print("  ✓ No alerts triggered")


if __name__ == "__main__":
    main()
