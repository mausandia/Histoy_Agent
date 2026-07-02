"""
MODULE 3.05 — Failure Handling
Concept: Production agents fail in predictable ways. Handle them gracefully
         with retries, fallbacks, circuit breakers, and self-healing.

Failure taxonomy for LLM agents:
  - Transient:  API timeout, rate limit → retry with backoff
  - Structural: wrong output format → self-heal with correction prompt
  - Semantic:   factually wrong answer → validate against known facts
  - Tool:       tool unavailable / returns error → fallback to alternative
  - Budget:     token/cost limit exceeded → truncate or summarize

Key questions:
  - What is exponential backoff and why does random jitter matter?
  - What is a circuit breaker pattern?
  - How do you detect semantic failures without ground truth?
  - When should you degrade gracefully vs. fail loudly?
"""

import sys, os, json, time, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import requests
from dataclasses import dataclass, field
from functools import wraps
from typing import Callable, Any
from backend.hybrid_client import client, HybridClient

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")

def load_data(filename):
    with open(os.path.join(DATA_DIR, filename)) as f:
        return json.load(f)

KB = load_data("knowledge_base.json")


# ── 1. Retry with exponential backoff ─────────────────────────────────────────

@dataclass
class RetryConfig:
    max_attempts:   int   = 3
    base_delay_s:   float = 1.0
    max_delay_s:    float = 30.0
    backoff_factor: float = 2.0
    jitter:         bool  = True

def with_retry(config: RetryConfig = None):
    """Decorator: retry on exception with exponential backoff + jitter."""
    cfg = config or RetryConfig()

    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args, **kwargs) -> Any:
            last_exc = None
            for attempt in range(1, cfg.max_attempts + 1):
                try:
                    return fn(*args, **kwargs)
                except Exception as e:
                    last_exc = e
                    if attempt == cfg.max_attempts:
                        raise
                    delay = min(cfg.base_delay_s * (cfg.backoff_factor ** (attempt - 1)), cfg.max_delay_s)
                    if cfg.jitter:
                        delay *= (0.5 + random.random())  # ±50% jitter
                    print(f"  [Retry {attempt}/{cfg.max_attempts}] {type(e).__name__}: {e}. Waiting {delay:.1f}s...")
                    time.sleep(delay)
            raise last_exc
        return wrapper
    return decorator


# ── 2. Circuit breaker ────────────────────────────────────────────────────────

class CircuitBreaker:
    """
    Opens after threshold failures, preventing cascading failures.
    After reset_timeout, tries one request (half-open state).
    """

    def __init__(self, failure_threshold: int = 3, reset_timeout: float = 30.0):
        self.failure_threshold = failure_threshold
        self.reset_timeout     = reset_timeout
        self.failure_count     = 0
        self.last_failure_time: float | None = None
        self.state             = "closed"   # closed | open | half-open

    def call(self, fn: Callable, *args, **kwargs) -> Any:
        if self.state == "open":
            if self.last_failure_time and time.time() - self.last_failure_time > self.reset_timeout:
                self.state = "half-open"
                print("  [CircuitBreaker] Half-open: testing...")
            else:
                raise RuntimeError(f"Circuit OPEN — too many recent failures ({self.failure_count})")

        try:
            result = fn(*args, **kwargs)
            if self.state == "half-open":
                self.reset()
                print("  [CircuitBreaker] Closed — service recovered")
            return result
        except Exception as e:
            self.failure_count += 1
            self.last_failure_time = time.time()
            if self.failure_count >= self.failure_threshold:
                self.state = "open"
                print(f"  [CircuitBreaker] OPEN after {self.failure_count} failures")
            raise

    def reset(self):
        self.failure_count     = 0
        self.last_failure_time = None
        self.state             = "closed"

    def status(self) -> dict:
        return {"state": self.state, "failures": self.failure_count}


# ── 3. Provider fallback chain ────────────────────────────────────────────────

class FallbackChain:
    """
    Try providers in order; fall back to the next on failure.
    Ollama → Anthropic → cached_response → error message
    """

    def __init__(self):
        self.ollama_client     = HybridClient(local_model="llama3.2:3b")
        self.anthropic_client  = HybridClient(cloud_model="claude-haiku-4-5-20251001")
        self._cache: dict[str, str] = {}

    def generate(self, prompt: str, max_tokens: int = 300) -> tuple[str, str]:
        """Returns (answer, provider_used)."""
        # 1. Try Ollama
        try:
            result = self.ollama_client.generate(prompt, max_tokens=max_tokens)
            self._cache[prompt[:100]] = result.text
            return result.text, "ollama"
        except Exception as e:
            print(f"  [Fallback] Ollama failed: {e}")

        # 2. Try Anthropic cloud
        try:
            result = self.anthropic_client.generate(prompt, max_tokens=max_tokens, force_cloud=True)
            self._cache[prompt[:100]] = result.text
            return result.text, "anthropic"
        except Exception as e:
            print(f"  [Fallback] Anthropic failed: {e}")

        # 3. Try cache
        cache_key = prompt[:100]
        if cache_key in self._cache:
            print("  [Fallback] Serving from cache")
            return self._cache[cache_key], "cache"

        # 4. Graceful degradation
        return f"[Service unavailable] Unable to answer: '{prompt[:60]}...'", "degraded"


# ── 4. Output validation + self-healing ───────────────────────────────────────

@dataclass
class ValidationResult:
    valid:    bool
    issues:   list[str] = field(default_factory=list)
    score:    float      = 1.0    # 0.0–1.0

def validate_historical_answer(question: str, answer: str) -> ValidationResult:
    """
    Heuristic validation of a historical answer.
    Checks for: minimum length, year format consistency, non-refusal.
    """
    issues = []
    score  = 1.0

    if len(answer.split()) < 20:
        issues.append("answer too short (< 20 words)")
        score -= 0.3

    refusal_markers = ["i don't know", "i cannot", "i'm not sure", "i apologize"]
    if any(m in answer.lower() for m in refusal_markers):
        issues.append("answer contains refusal language")
        score -= 0.4

    if any(kw in question.lower() for kw in ["when", "year", "century", "date"]):
        import re
        if not re.search(r"\b\d{1,4}\s*(BCE|CE|BC|AD|\bth\b|\bst\b|\bnd\b|\brd\b)", answer):
            issues.append("date-related question but no date/year found in answer")
            score -= 0.2

    return ValidationResult(valid=score >= 0.6, issues=issues, score=max(0.0, score))


def self_heal(question: str, answer: str, issues: list[str]) -> str:
    """Request a corrected answer based on identified issues."""
    issues_str = "; ".join(issues)
    prompt = (
        f"The following answer has quality issues: {issues_str}\n\n"
        f"Question: {question}\n"
        f"Original answer: {answer}\n\n"
        f"Please provide an improved answer that fixes these specific issues:"
    )
    result = client.generate(prompt, max_tokens=400)
    return result.text


def generate_with_validation(question: str, max_healing_attempts: int = 2) -> dict:
    """Generate an answer, validate it, and self-heal if needed."""
    answer   = client.generate(question, max_tokens=300).text
    history  = [{"attempt": 1, "answer": answer}]

    for attempt in range(1, max_healing_attempts + 1):
        validation = validate_historical_answer(question, answer)
        if validation.valid:
            break
        print(f"  [Validation] Attempt {attempt}: score={validation.score:.2f} issues={validation.issues}")
        answer = self_heal(question, answer, validation.issues)
        history.append({"attempt": attempt + 1, "answer": answer})

    final_validation = validate_historical_answer(question, answer)
    return {
        "question":   question,
        "answer":     answer,
        "valid":      final_validation.valid,
        "score":      final_validation.score,
        "issues":     final_validation.issues,
        "attempts":   len(history),
        "healed":     len(history) > 1,
    }


# ── 5. Budget-aware generation ────────────────────────────────────────────────

class TokenBudget:
    """Track token usage and enforce per-session budget."""

    def __init__(self, max_tokens: int = 10_000):
        self.max_tokens  = max_tokens
        self.used_tokens = 0

    def consume(self, tokens: int) -> bool:
        """Returns True if budget allows; False if exhausted."""
        if self.used_tokens + tokens > self.max_tokens:
            return False
        self.used_tokens += tokens
        return True

    def remaining(self) -> int:
        return max(0, self.max_tokens - self.used_tokens)

    def status(self) -> str:
        pct = self.used_tokens / self.max_tokens * 100
        return f"{self.used_tokens}/{self.max_tokens} tokens ({pct:.0f}% used)"


def budget_aware_generate(question: str, budget: TokenBudget, max_tokens: int = 300) -> dict:
    if not budget.consume(max_tokens):
        # Graceful degradation: truncate max_tokens to remaining budget
        remaining = budget.remaining()
        if remaining < 50:
            return {"answer": "[Budget exhausted]", "truncated": True, "tokens_used": 0}
        max_tokens = remaining
        print(f"  [Budget] Truncating to {max_tokens} tokens (remaining budget)")

    result = client.generate(question, max_tokens=max_tokens)
    return {
        "answer":       result.text,
        "truncated":    max_tokens < 300,
        "tokens_used":  result.tokens_estimated,
        "budget_status": budget.status(),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Provider: {client.status()['active_provider']}\n")

    # 1. Retry demonstration
    print("=== 1. RETRY WITH BACKOFF ===")
    attempts = [0]
    @with_retry(RetryConfig(max_attempts=3, base_delay_s=0.1))
    def flaky_function():
        attempts[0] += 1
        if attempts[0] < 3:
            raise ConnectionError(f"Simulated timeout (attempt {attempts[0]})")
        return client.generate("What was the Roman Forum?", max_tokens=80).text

    try:
        answer = flaky_function()
        print(f"Succeeded after {attempts[0]} attempt(s): {answer[:100]}")
    except Exception as e:
        print(f"Failed permanently: {e}")

    # 2. Fallback chain
    print("\n=== 2. PROVIDER FALLBACK CHAIN ===")
    chain = FallbackChain()
    answer, provider = chain.generate("What ended the Islamic Golden Age?", max_tokens=150)
    print(f"Provider used: {provider}")
    print(f"Answer: {answer[:200]}")

    # 3. Self-healing validation
    print("\n=== 3. VALIDATION + SELF-HEALING ===")
    questions = [
        "What year did Rome fall?",
        "What were the effects of the Black Death on European society?",
    ]
    for q in questions:
        result = generate_with_validation(q)
        healed = "→ healed" if result["healed"] else ""
        print(f"\nQ: {q}")
        print(f"  Score: {result['score']:.2f}  Valid: {result['valid']}  Attempts: {result['attempts']} {healed}")
        if result["issues"]:
            print(f"  Issues: {result['issues']}")
        print(f"  Answer: {result['answer'][:150]}...")

    # 4. Budget-aware generation
    print("\n=== 4. TOKEN BUDGET ===")
    budget = TokenBudget(max_tokens=500)  # tight budget for demonstration
    for q in ["Describe the Silk Road.", "Explain the fall of Constantinople.", "Who was Genghis Khan?"]:
        result = budget_aware_generate(q, budget, max_tokens=200)
        print(f"  Q: {q[:40]:<40} | {result['budget_status']} | truncated={result['truncated']}")

    # 5. Circuit breaker
    print("\n=== 5. CIRCUIT BREAKER ===")
    cb = CircuitBreaker(failure_threshold=2, reset_timeout=5.0)
    def always_fails():
        raise ConnectionError("Service unavailable")

    for i in range(4):
        try:
            cb.call(always_fails)
        except Exception as e:
            print(f"  Call {i+1}: {type(e).__name__}: {str(e)[:60]} | State: {cb.status()['state']}")


if __name__ == "__main__":
    main()
