# Level 2 — Model Control: Theory & Practice

> Domain: Universal History AI System  
> Prerequisite: Level 1 Fundamentals  
> New dependency: `instructor`, `pydantic`

---

## How Level 2 builds on Level 1

| Level 1 built | Level 2 adds |
|---|---|
| Raw text generation | Structured, typed outputs |
| Embedding-based retrieval | Tool-augmented generation |
| Simple prompts | Reasoning-controlled prompts |
| Free-form answers | Schema-validated answers |

---

## 01 · Advanced Prompting

### Core concept
Control *how* the model reasons, not just *what* it reasons about. The same model produces qualitatively different answers depending on prompt structure.

### Techniques

**Few-shot** — provide solved examples before the real question:
```
Q: [example]  A: [example answer]
Q: [example]  A: [example answer]
Q: [YOUR QUESTION]  A:
```

**Chain-of-thought (CoT)** — force intermediate reasoning steps:
```python
prompt = f"{question}\nThink step by step:"
# or with few-shot reasoning examples
```

**Self-consistency** — sample N times, aggregate:
```python
answers = [model.generate(question) for _ in range(N)]
# High variance → uncertain. Low variance → reliable.
```

**Role prompting** — shift knowledge emphasis via persona:
```python
system = "You are a military historian specializing in..."
```

**Prompt chaining** — pipeline of refinements:
```
Stage 1: identify events → Stage 2: deep-analyze → Stage 3: synthesize
```

### What the code does
[advanced_prompting.py](01_advanced_prompting/advanced_prompting.py) runs all 5 techniques on Universal History questions and compares outputs.

### Experiment
Add a feminist historian role to the role comparison. Does it surface different causes for Rome's collapse?

### Checkpoint questions
- [ ] Why does CoT improve accuracy on multi-step questions but not simple factual recall?
- [ ] You run self-consistency 5 times and get 4 different answers. What does this tell you?
- [ ] What is the risk of role prompting without retrieval-based grounding?

---

## 02 · Structured Outputs

### Core concept
Replace free-text LLM output with validated Pydantic models. `instructor` patches the Anthropic client to retry until schema validation passes.

### How instructor works
```python
import instructor, anthropic
from pydantic import BaseModel

client = instructor.from_anthropic(anthropic.Anthropic())

class HistoricalEvent(BaseModel):
    name: str
    date: str
    era:  Era     # Enum validated
    causes: list[str]  # min 1, max 5

event = client.messages.create(
    model="claude-haiku-4-5-20251001",
    max_tokens=1024,
    messages=[{"role": "user", "content": text}],
    response_model=HistoricalEvent,   # ← magic
)
# event is a validated HistoricalEvent instance, not a string
```

### Shared schemas
All Level 2+ models live in [backend/schemas.py](../backend/schemas.py):

| Model | Fields | Used for |
|---|---|---|
| `HistoricalEvent` | name, date, era, region, causes, effects | Event extraction |
| `Empire` | name, founding_date, collapse_date, capital, achievements | Empire data |
| `HistoricalFigure` | name, civilization, role, key_actions, legacy | Biography extraction |
| `CausalityChain` | trigger, steps, outcome, confidence | Causality analysis |
| `CivilizationComparison` | similarities, differences, verdict | Comparative analysis |

### What the code does
[structured_outputs.py](02_structured_outputs/structured_outputs.py) extracts typed entities from every KB entry and saves `data/structured_events.json` — the first structured dataset in the history system.

### Experiment
Add `counterfactual: str` to `HistoricalFigure`. Does the model speculate appropriately or hallucinate?

### Checkpoint questions
- [ ] What happens when instructor validation fails? How many retries by default?
- [ ] Why is `confidence: float = Field(ge=0.0, le=1.0)` better than asking the model to say "I'm not sure"?
- [ ] When would you prefer free-text output over structured?

---

## 03 · Function Calling (Tool Use)

### Core concept
The LLM decides which tools to call and with what arguments. Your code executes them and returns results. The model reasons over results to produce a grounded final answer.

### Tool use loop
```
messages = [user_question]

loop:
    response = model(messages, tools=TOOL_DEFS)
    
    if stop_reason == "end_turn":
        return response.text          # done
    
    if stop_reason == "tool_use":
        execute each tool_use block
        append tool_results to messages
        continue                       # model gets results, reasons further
```

### Tool definition structure (Anthropic format)
```json
{
  "name": "search_history",
  "description": "Search the history knowledge base semantically",
  "input_schema": {
    "type": "object",
    "properties": {
      "query": {"type": "string", "description": "Search query"},
      "top_k": {"type": "integer", "default": 3}
    },
    "required": ["query"]
  }
}
```

### Tools available
Defined in [data/tool_definitions.json](../data/tool_definitions.json):

| Tool | What it does |
|---|---|
| `search_history` | Semantic search over knowledge base |
| `get_empire_timeline` | Timeline data for a named empire |
| `calculate_time_span` | Years between two historical dates |
| `compare_civilizations` | Multi-dimension civilization comparison |
| `get_causality_chain` | Trigger → intermediate steps → outcome |

### What the code does
[function_calling.py](03_function_calling/function_calling.py) implements the full agentic loop and runs 3 research questions that require multiple tool calls.

### Experiment
Add `get_historical_figure` tool. Ask: *"Who were the key figures in Rome's fall and what did each do?"*

### Checkpoint questions
- [ ] Why must tool results be returned as `tool_result` messages rather than just new user messages?
- [ ] What happens if you set `max_iter=1` for a question needing 3 tool calls?
- [ ] When would you limit which tools are available per question?

---

## 04 · Constrained Generation

### Core concept
Prompt instructions alone don't guarantee output format. Compare 4 strategies across the reliability spectrum.

### Strategy comparison

| Strategy | How it works | Failure mode | Best for |
|---|---|---|---|
| Prompt JSON | Ask nicely in the prompt | Model adds prose, breaks JSON | Prototyping |
| JSON mode | Strong system prompt | Still may fail on complex schemas | Simple structures |
| instructor | Tool schema + Pydantic retry | Slow on many retries | Production pipelines |
| Regex | Pattern matching on raw text | Can't extract what regex can't see | Dates, IDs, codes |

### The instructor retry mechanism
```python
# instructor internally does:
for attempt in range(max_retries):
    response = client.messages.create(...)
    try:
        return ResponseModel(**parse_json(response))
    except ValidationError as e:
        # Append validation errors to messages
        messages.append({"role": "user", "content": f"Fix these errors: {e}"})
```

### Validated timeline output
The module builds a chronological `TimelineEntry` list from all KB entries — sorted by year, with validated `type` enum values.

### What the code does
[constrained_generation.py](04_constrained_generation/constrained_generation.py) runs all 4 strategies on the same KB entry, counts reliability, and builds a validated timeline.

### Experiment
Add `caveats: Optional[str]` to `TimelineEntry`. Does the model use it for approximate dates?

### Checkpoint questions
- [ ] Why does instructor use a tool schema internally rather than just a system prompt?
- [ ] Processing 10,000 texts/day: which strategy minimizes failure rate while keeping cost reasonable?
- [ ] What type of historical data is regex extraction best suited for?

---

## Concept progression: Level 1 → Level 2

```
Level 1: embed text → retrieve → generate (free text)
                                      ↓
Level 2: same pipeline + typed schemas + tool augmentation + reasoning control
                                      ↓
Level 3 (next): give the model memory and let it plan multi-step research tasks
```

## End-to-end L2 challenge

Build a function that takes a natural language question like:

> *"Which empires that fell between 200 CE and 600 CE share structural similarities with modern states at risk?"*

And returns a structured `HistoricalAnalysis` object (defined in `backend/schemas.py`) that:
1. Uses CoT to reason about the time period
2. Calls `search_history` to retrieve relevant entries
3. Uses `CivilizationComparison` to compare identified empires
4. Builds a `CausalityChain` from collapse triggers to outcomes
5. Returns everything as a validated Pydantic model
