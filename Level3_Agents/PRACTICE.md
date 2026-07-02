# Level 3 — Agents: Theory & Practice

> Domain: Universal History AI System  
> Prerequisite: Level 2 Model Control  
> New dependency: `sqlite3` (stdlib), `numpy` (already installed)

---

## How Level 3 builds on Level 2

| Level 2 built | Level 3 adds |
|---|---|
| Single-turn structured outputs | Multi-turn agent loops |
| Function calling (one tool at a time) | ReAct: reason before every tool call |
| Prompt engineering | Self-healing from bad outputs |
| Stateless pipelines | Explicit state machines + resumability |
| Single provider | Retry, fallback chains, circuit breakers |

---

## 01 · In-Context Learning (ICL)

### Core concept
Teach the model new behavior by placing solved examples in the context window. No weight updates. No fine-tuning. Just examples.

### The selection problem
With a pool of N examples, which k do you include?

| Strategy | How | When to use |
|---|---|---|
| Static | Always the same k examples | Fixed output format, small pool |
| Random | Shuffle and pick k | Baseline only |
| Keyword | Metadata filter | When categories are known and clean |
| **Dynamic** | Embed query + examples, cosine top-k | Almost always — best quality |

### Dynamic selection algorithm
```python
q_vec  = embed(query)
scores = [cosine(q_vec, ex.vector) for ex in pool]
top_k  = sorted(pool, key=scores, reverse=True)[:k]
```

### k sensitivity
More examples is not always better:
- **k=0** (zero-shot): no format guidance
- **k=1**: minimal pattern signal
- **k=3**: typically optimal
- **k=5+**: diminishing returns, context bloat

### Mental model
ICL is like giving the model an open-book exam with worked solutions. The model copies the *reasoning style* and *output format*, not just the answers.

### Checkpoint questions
- Why does dynamic selection outperform random selection on domain-specific queries?
- What is the "label noise" problem? How can wrong examples hurt ICL performance?
- If you had unlimited context, would k=50 be better than k=3? Why or why not?

---

## 02 · ReAct Agent (Reason + Act)

### Core concept
The model outputs explicit reasoning before every action. This creates an auditable trace and reduces random tool selection.

### ReAct trace format
```
Thought: I need to find when Rome fell.
Action: calculate_time_span
Action Input: {"start_date": "476 CE", "end_date": "1453 CE"}
Observation: 977 years between 476 CE and 1453 CE.

Thought: Now I have the time span. I need the causes.
Action: search_history
Action Input: {"query": "fall of Rome causes"}
Observation: [kb_001] Military overextension, economic strain...

Thought: I have enough to answer.
Action: final_answer
Action Input: {"answer": "977 years separated them. Rome fell due to..."}
```

### Why reasoning before action helps
Each `Thought` token shifts the probability distribution for the next `Action`. Committing to a reasoning chain reduces random or redundant tool calls.

### Failure modes
| Problem | What happens | Recovery |
|---|---|---|
| Model skips `Thought:` | Fallback to raw text | Parser defaults gracefully |
| Invalid JSON in `Action Input:` | `json.loads` fails | Use `{}` empty dict fallback |
| Model invents a non-existent tool | Error observation returned | Model self-corrects next step |
| Loop never terminates | Max steps exceeded | Hard limit enforced by runner |

### ReAct vs direct generation
Use ReAct when the question *requires* external data or computation. Direct generation is faster for questions the model already knows.

### Checkpoint questions
- Why does explicit reasoning improve tool selection quality?
- What is the risk of long reasoning chains (token cost, drift)?
- How would you detect when a ReAct agent is stuck in a loop?

---

## 03 · Memory

### Core concept
Agents need persistent memory to be useful across turns and sessions. Different memory types solve different parts of the recall problem.

### Four memory types

| Type | Store | Scope | Retrieval |
|---|---|---|---|
| Short-term | In-context list | Current session | Recency (sliding window) |
| Long-term | SQLite facts | Across sessions | Keyword search |
| Semantic | Embedding vectors | Across sessions | Cosine similarity |
| Episodic | SQLite session log | Across sessions | Session ID / topic |

### Short-term: sliding window
```python
# Keep last N messages within a char budget
while len(messages) > max_messages or total_chars > max_chars:
    messages.pop(0)
```

### Long-term: keyword search with access counts
Frequently accessed facts bubble up — a simple importance heuristic:
```python
SELECT * FROM facts WHERE content LIKE ? ORDER BY access_count DESC
```

### Semantic: associative recall
Vector similarity finds memories by meaning, not keywords:
```python
q_vec  = embed("economic collapse of empires")
# Matches: "Rome fell due to financial strain" — different words, same concept
```

### The fundamental tension
More memory = better context, but more tokens = higher cost and potential distraction. Each memory type addresses a different part of this trade-off.

### Checkpoint questions
- Why is conversation history alone insufficient for long-running agents?
- What is the difference between storing a fact as text vs. as an embedding?
- What are the risks of unbounded memory growth?

---

## 04 · State Management

### Core concept
Complex multi-step tasks require explicit state — a single source of truth that every phase reads from and writes back to.

### State machine: historical research pipeline
```
PLANNING → SEARCHING → ANALYZING → DRAFTING → REVIEWING → DONE
```

Each phase is a pure function `state → state`:
```python
def phase_planning(state: ResearchState) -> ResearchState:
    state.sub_queries = decompose(state.question)
    state.transition(ResearchPhase.SEARCHING)
    return state
```

### Why explicit state?

| Implicit state | Explicit state |
|---|---|
| Variables scattered in code | Single dataclass object |
| Crash = restart from scratch | Crash = resume from last phase |
| No audit trail | Full phase history logged |
| Hard to test phases independently | Pure functions, easy to unit test |

### Resumability
```python
# Re-run only from ANALYZING after fixing a bug
state.retrieved = [...]      # pre-populated from first run
resume_from_phase(state, ResearchPhase.ANALYZING)
```

This is the key production benefit: when step 4 of 6 fails, you fix it and re-run only step 4+, not steps 1–3.

### Error recovery
The runner skips to the next phase on exception, logging the error without crashing the pipeline:
```python
except Exception as e:
    state.log_error(str(e))
    state.transition(next_phase)
```

### Checkpoint questions
- What is a state graph, and when do you need one instead of a linear machine?
- How does explicit state enable debugging that implicit state cannot?
- What is the trade-off between fine-grained phases (more resumability) and coarse phases (simpler code)?

---

## 05 · Failure Handling

### Core concept
Production agents fail in predictable ways. The goal is not to prevent all failures, but to handle each type gracefully.

### Failure taxonomy

| Type | Cause | Strategy |
|---|---|---|
| Transient | API timeout, rate limit | Retry with exponential backoff |
| Structural | Wrong output format | Self-heal with correction prompt |
| Semantic | Factually wrong answer | Validate + re-generate |
| Tool | Provider unavailable | Fallback chain |
| Budget | Token/cost limit exceeded | Truncate or degrade |

### Exponential backoff + jitter
```python
delay = base_delay * (2 ** attempt)
delay *= (0.5 + random.random())  # ±50% jitter desynchronizes retrying clients
```

### Circuit breaker states
```
CLOSED → (N failures) → OPEN → (timeout elapsed) → HALF-OPEN
                                                   ↓ success → CLOSED
                                                   ↓ failure → OPEN
```
The circuit breaker stops retries from hammering a dead service. It combines naturally with retry: retry handles transient blips, circuit breaker handles sustained outages.

### Provider fallback chain
```
Ollama (local, free) → Anthropic cloud (paid) → Cache → [Service unavailable]
```

### Self-healing validation
```python
validation = validate_historical_answer(question, answer)
if not validation.valid:
    answer = self_heal(question, answer, validation.issues)
```
Validation heuristics (without ground truth): minimum length, refusal language detection, date presence for date questions.

### Graceful degradation vs. fail loudly
- **Degrade gracefully** when partial service is better than no service (serve cached response, truncate output)
- **Fail loudly** when incorrect output is worse than no output (financial calculations, medical advice, security decisions)

### Checkpoint questions
- What is exponential backoff and why does random jitter matter?
- How does a circuit breaker prevent cascading failures?
- How do you detect semantic failures without access to ground truth?
- When should you degrade gracefully vs. fail loudly?

---

## Concept connections

```
ICL (3.01) ──────────────────────────────► Provides few-shot examples to the ReAct agent
                                            (system prompt or first-turn context)

ReAct (3.02) ────────────────────────────► Uses tool calls + reasoning traces
                                            inside the state machine phases (3.04)

Memory (3.03) ───────────────────────────► Short-term feeds conversation history to ReAct
                                            Long-term recalls relevant facts for ANALYZING phase

State (3.04) ────────────────────────────► Gives failure handling (3.05) a clean recovery point:
                                            retry failed phase, not the entire pipeline

Failure Handling (3.05) ─────────────────► Wraps all LLM calls across 3.01–3.04
                                            (retry decorator, circuit breaker, fallback chain)
```

---

## End-to-end Level 3 challenge

Build a **resilient research agent** that combines all five concepts:

1. **ICL (3.01):** Seed the agent with 3 dynamically selected historical examples before it starts reasoning
2. **ReAct (3.02):** Use the ReAct loop to decompose the question and call tools
3. **Memory (3.03):** Store each sub-answer to long-term memory; recall related facts at the start of each ReAct step
4. **State (3.04):** Wrap the entire ReAct session in a `ResearchState` so it can be paused and resumed
5. **Failure Handling (3.05):** Wrap every LLM call with `@with_retry` and route through `FallbackChain`

**Test question:** "Trace the economic consequences of the Mongol invasions from 1220 CE to the fall of the Silk Road."

Expected output: a structured report with sourced claims, validated for length and date accuracy, produced without crashing even if one LLM call fails.
