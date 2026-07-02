# Level 1 Fundamentals — Theory & Practice Notebook

> Domain: Universal History AI System  
> Stack: Python · Ollama (local) · Anthropic API (fallback)  
> Run each module: `python Level1_Fundamentals/0N_<name>/<name>.py`

---

## How to use this notebook

Each section follows the same structure:

1. **Core concept** — the idea in plain language
2. **Mental model** — an analogy that sticks
3. **Key formulas / mechanics** — the math you need to read code
4. **What the code does** — what to look for when you run it
5. **Experiment** — small change to make before moving on
6. **Checkpoint questions** — answer these before continuing

---

## 01 · Tokenization

### Core concept

Before any LLM sees text, it converts characters into **tokens** — integer IDs that map to subword units. A token is not a word. It can be a full word, a prefix, a suffix, punctuation, or even a single byte.

```
"Mesopotamia"  →  ["Mes", "op", "ot", "amia"]   (4 tokens)
"Rome"         →  ["Rome"]                        (1 token)
```

### Mental model

Think of tokenization as **currency exchange**. Before entering the LLM economy, your text is converted to a fixed denomination (tokens). Rare words cost more "coins" because the algorithm has seen them less often and splits them into smaller, more common pieces.

### Key mechanics — Byte-Pair Encoding (BPE)

BPE is the algorithm behind GPT-4's tokenizer (`cl100k_base`):

1. Start with individual characters as the vocabulary
2. Count the most frequent pair of adjacent symbols
3. Merge that pair into a new symbol
4. Repeat until vocabulary size is reached (GPT-4: 100,277 tokens)

Result: common words become single tokens; rare words get split.

**WordPiece** (BERT) works similarly but scores merges by likelihood rather than frequency. It uses `##` to mark continuation subwords:

```
"tokenization"  →  ["token", "##ization"]
```

### Token cost formula

```
cost_fraction = token_count / context_window_size

# GPT-4: 128,000 token window
# Claude 3: 200,000 token window
```

A passage costing 150 tokens uses 0.12% of GPT-4's context — negligible.  
A 500-page book (~200,000 tokens) fills it completely.

### What the code does

[tokenization.py](01_tokenization/tokenization.py) runs four Universal History passages through two tokenizers and prints:

- The raw token list for each passage
- Token count per tokenizer (BPE vs WordPiece)
- Token/word ratio — how "expensive" the text is
- An LLM explanation of *why* those splits happened

**Watch for:** "silk_road" vs "mesopotamia" — which costs more tokens per word and why?

### Experiment

Open [history_passages.json](../data/history_passages.json) and add a passage in a non-Latin script (e.g., Arabic or Chinese). Re-run the module. Observe how token counts explode — non-Latin languages are underrepresented in BPE training corpora.

### Checkpoint questions

- [ ] Why does BPE produce fewer unique tokens than a word-level vocabulary?
- [ ] A passage has 80 words and 120 tokens. What does a ratio > 1.0 tell you?
- [ ] Why does the same sentence tokenize differently in GPT-4 vs BERT?

---

## 02 · Embeddings

### Core concept

An **embedding** is a dense vector of floating-point numbers that encodes the *meaning* of text in a high-dimensional space. Semantically similar texts produce vectors that point in similar directions. The model has no knowledge of dates or geography — it learns proximity entirely from co-occurrence patterns in training text.

```
embed("Roman Empire collapse") ≈ embed("Han Dynasty fall")   # high cosine similarity
embed("Roman Empire collapse") ≈ embed("Olympic games")       # low cosine similarity
```

### Mental model

Imagine a library where every book floats in 3D space. Books about similar topics cluster together. Embeddings do this in 768 or 1536 dimensions instead of 3. You can't visualize it directly — but you can measure distances and project it to 2D with PCA.

### Key mechanics

`nomic-embed-text` (used locally via Ollama) produces **768-dimensional** vectors.  
Each dimension is a learned feature — not interpretable individually, but collectively they encode meaning.

**Cosine similarity** measures the angle between two vectors:

```
similarity(A, B) = (A · B) / (|A| × |B|)

Range: -1.0 (opposite) to 1.0 (identical)
Practical range for text: 0.5 (unrelated) to 0.99 (near-duplicate)
```

**Why cosine and not Euclidean distance?**  
Cosine ignores magnitude (document length) and focuses on direction (topic). A short tweet and a long article about Rome will have similar cosine similarity to a query about Rome, even though their Euclidean distance would be large.

### Dimensionality reduction for visualization

PCA (Principal Component Analysis) projects 768 dimensions to 2 while preserving maximum variance:

```
768D vector → PCA → 2D coordinate → scatter plot
```

Information is lost, but clusters remain visible.

### What the code does

[embeddings.py](02_embeddings/embeddings.py) embeds 18 civilizations and events, then:

- Finds the top-5 most similar entities to "Roman Empire", "World War I", and "Islamic Caliphate"
- Generates `clusters_pca.png` — a 2D map of history in embedding space

**Watch for:** Do empires cluster together? Do pandemics cluster separately from revolutions?

### Experiment

Add `"COVID-19 (2020 CE)": "Global pandemic caused by SARS-CoV-2 coronavirus, killing millions and disrupting economies worldwide."` to [civilizations.json](../data/civilizations.json). Re-run. Does it cluster near "Black Death (1347 CE)"?

### Checkpoint questions

- [ ] Two texts have cosine similarity 0.92. Are they about the same topic?
- [ ] Why does PCA lose information when going from 768D to 2D?
- [ ] If you normalize all vectors to unit length, how does cosine similarity relate to dot product?

---

## 03 · Transformers & Attention

### Core concept

The **Transformer** architecture (Vaswani et al., 2017) processes all tokens in a sequence simultaneously using **self-attention**: each token looks at every other token and decides how much to "attend to" it. This replaces the sequential processing of RNNs and enables parallelization.

```
Input:  ["Napoleon", "'s", "army", "was", "defeated", "at", "Waterloo"]
          ↕ every token attends to every other token
Output: context-aware representations for each token
```

### Mental model

Think of a roundtable where every historian can talk to every other historian simultaneously. Each person weights how much they listen to each other based on relevance to what they're saying. "defeated" listens heavily to "Napoleon" and "Waterloo" because those are its relevant context. "at" listens to almost no one because it's a stop word.

### Key mechanics

**Scaled dot-product attention:**

```
Attention(Q, K, V) = softmax(QKᵀ / √d_k) · V

Where:
  Q = Query matrix  (what am I looking for?)
  K = Key matrix    (what do I offer?)
  V = Value matrix  (what do I contribute?)
  d_k = key dimension (scaling factor to prevent vanishing gradients)
```

**Multi-head attention** runs this in parallel across H heads (BERT-base: 12 heads per layer, 12 layers):

```
MultiHead(Q,K,V) = Concat(head_1, ..., head_H) · W_O
```

Each head learns different relationship patterns — one head might track syntactic dependencies, another coreference, another positional proximity.

**Positional encoding** adds sinusoidal signals to token embeddings so the model knows token order (since attention itself is order-agnostic).

### What the code does

[transformers_attention.py](03_transformers/transformers_attention.py) loads `bert-base-uncased`, runs a Napoleon sentence through it, and:

- Extracts attention weights from all 12 layers × 12 heads
- Plots a heatmap of layer 6, head 1 attention
- Finds the top-10 token pairs with highest average attention
- Asks the LLM to explain why those pairs have high attention

**Watch for:** Does "defeated" attend strongly to "Napoleon"? Does "emperor" attend to "returned"?

### Experiment

Change the analyzed sentence index in `main()` from `HISTORICAL_SENTENCES[2]` to `HISTORICAL_SENTENCES[0]` (Julius Caesar). Compare the attention heatmap. Does "Caesar" attend to "Rubicon" and "dictator"?

### Checkpoint questions

- [ ] Why is attention scaled by `√d_k`?
- [ ] What does it mean when a token attends uniformly to all other tokens?
- [ ] Why does BERT use 12 attention heads instead of 1?

---

## 04 · Similarities

### Core concept

**Similarity** measures how close two embeddings are. The choice of metric matters: different metrics capture different properties of the vector space, and the right choice depends on whether your embeddings are normalized, the dimensionality, and what "similar" means for your task.

### Mental model

Three ways to measure "closeness" between two cities on a map:
- **Cosine:** angle between the directions from origin — ignores how far away they are
- **Euclidean:** straight-line distance — depends on both direction and magnitude
- **Dot product:** projection of one onto the other — rewards both similarity and magnitude

### Key mechanics

| Metric | Formula | Range | Use when |
|---|---|---|---|
| Cosine similarity | `(A·B) / (\|A\| × \|B\|)` | -1 to 1 | Embeddings vary in magnitude (different doc lengths) |
| Euclidean distance | `√Σ(aᵢ - bᵢ)²` | 0 to ∞ | Embeddings are normalized or magnitude matters |
| Dot product | `Σ aᵢ × bᵢ` | -∞ to ∞ | Embeddings are unit-normalized (then equals cosine) |

**Semantic search** uses cosine similarity to rank a corpus against a query:

```
query_vector = embed("empire collapse due to invasion")
scores = [cosine(query_vector, doc_vector) for doc_vector in corpus]
top_k = sorted(scores, reverse=True)[:k]
```

No keywords needed — the model finds conceptual matches.

### Similarity thresholds (approximate, with `nomic-embed-text`)

```
> 0.90  Nearly identical meaning
  0.75  Strongly related topic
  0.60  Loosely related
< 0.50  Unrelated
```

### What the code does

[similarities.py](04_similarities/similarities.py) embeds 16 historical events, then:

- Runs 3 semantic search queries (empire collapse, plague, revolution)
- Compares cosine / Euclidean / dot-product on 3 known-similar pairs

**Watch for:** "Fall of Western Rome" vs "Collapse of Han Dynasty" — cosine is high even though they happened 250 years apart on different continents.

### Experiment

Add a new query to the `queries` list in `main()`:

```python
"trade route enabling cultural and economic exchange"
```

Which events does it retrieve? Does "Silk Road opening" rank higher than "Age of Exploration"?

### Checkpoint questions

- [ ] If two vectors are unit-normalized, how does cosine similarity relate to Euclidean distance?
- [ ] A semantic search returns a result with score 0.55. Should you trust it?
- [ ] Why would keyword search fail to match "fall of Rome" with "Han Dynasty collapse"?

---

## 05 · Text Compression & Chunking

### Core concept

LLMs have a fixed **context window** (maximum tokens they can process at once). Long texts — books, Wikipedia articles, historical archives — must be split into **chunks** before embedding or generation. How you split dramatically affects retrieval quality.

```
Book (200,000 tokens) → chunker → N chunks of ~300 tokens each → embed each chunk
```

### Mental model

Imagine photocopying a 500-page book to fit on index cards. If you cut at arbitrary page boundaries (fixed chunking), a sentence might be split mid-thought. If you cut at paragraph breaks (paragraph chunking), each card holds a complete idea. The card size is your chunk size; the overlap is keeping the last sentence of the previous card on the next card.

### Key mechanics

**Fixed-size chunking:**
```
tokens → split every N tokens with M token overlap
Pro: predictable, fast
Con: splits mid-sentence, breaks context
```

**Sentence-aware chunking:**
```
split at sentence boundaries, accumulate until token limit
Pro: preserves semantic units
Con: variable chunk sizes
```

**Paragraph-aware chunking:**
```
split at paragraph breaks, merge until token limit
Pro: best semantic coherence
Con: paragraphs vary widely in length
```

**Overlap** prevents losing context at chunk boundaries. A 20-token overlap repeats the tail of chunk N at the head of chunk N+1:

```
|←── chunk 0 (200 tok) ──→|
                    |←── chunk 1 (200 tok) ──→|
                    ↑ 20 tok overlap
```

### What the code does

[text_compression.py](05_text_compression/text_compression.py) loads the Roman Empire long-form text and applies all three strategies, then:

- Reports chunk count, avg/min/max tokens per strategy
- Shows first 2 chunk previews per strategy
- Asks the LLM to summarize one chunk (demonstrating lossy compression)

**Watch for:** Fixed chunking will cut mid-sentence ("The emperor Diocle..."). Paragraph chunking keeps "Caesar's assassination..." as a coherent unit.

### Experiment

Change `chunk_size` in `chunk_fixed()` from 200 to 50. How many chunks does it produce? At what point does chunking become too granular for useful retrieval?

### Checkpoint questions

- [ ] Why does overlap increase total token count across all chunks?
- [ ] A RAG system retrieves the wrong chunk because a key fact spans two chunks. Which strategy would fix this?
- [ ] What is lost when the LLM summarizes a 200-token chunk into 20 tokens?

---

## 06 · Trade-offs

### Core concept

Every model choice is a **trade-off** across three axes: **speed**, **quality**, and **cost**. A 3B parameter model is faster and free locally but produces weaker answers than an 8B or a cloud model. Understanding where the curve breaks down for your task lets you choose the right model.

### Mental model

Think of models as tools in a workshop. A pocket knife (3B) handles most jobs quickly and is always in your pocket. A Swiss Army knife (8B) handles more, but it's heavier. A specialist's tool from a rental shop (cloud API) is the best for the job but costs money and takes time to fetch.

### Key mechanics

**Parameter count and quality:**  
More parameters → more capacity to memorize facts and reason across topics.  
But quality is sublinear: 8B is not 2.6× better than 3B, it's ~30-50% better on most benchmarks.

**Temperature** controls output randomness by scaling logits before softmax:

```
p(token) = softmax(logits / temperature)

temperature = 0.0  → always pick the highest-probability token (deterministic)
temperature = 1.0  → sample from the model's learned distribution (default)
temperature > 1.0  → flatten distribution, increase diversity (and hallucination risk)
```

**Tokens per second (throughput)** on M1 16GB:

```
llama3.2:3b  → ~30 tok/s  (fits entirely in GPU memory via Metal)
llama3.2:8b  → ~12 tok/s  (partially offloads, slower)
cloud API    → ~60 tok/s  (but +200ms network latency per call)
```

### What the code does

[tradeoffs.py](06_tradeoffs/tradeoffs.py):

- Benchmarks all 3 models on the first 2 history questions
- Prints a summary table: avg latency, tok/s, avg answer length
- Runs temperature exploration (0.0 → 1.5) on the same question
- Saves full results to `benchmark_results.json`

**Watch for:** At `temperature=0.0` the answer is almost always identical across runs. At `temperature=1.5` it may introduce invented facts (hallucinations).

### Experiment

Open [benchmark_config.json](../data/benchmark_config.json) and add a harder question:

```json
"Explain the economic theories behind the decline of the Roman denarius."
```

Re-run. Does 3B fail or hallucinate where 8B stays accurate? At what complexity does the quality gap become visible?

### Checkpoint questions

- [ ] Why does `temperature=0.0` not always produce the same token? (Hint: floating-point ties)
- [ ] A task requires strict factual accuracy. What temperature range should you use?
- [ ] You need to generate 10,000 short history summaries overnight. Which model/provider makes economic sense?

---

## 07 · Statistical Inference & RAG

### Core concept

**Retrieval-Augmented Generation (RAG)** combines a vector search index with an LLM: instead of relying on the model's parametric (baked-in) knowledge, it first retrieves relevant text from an external corpus and feeds it as context. This reduces hallucination and allows the model to answer questions about data it was never trained on.

```
Query → embed → cosine search over index → top-k chunks → LLM prompt → answer
```

### Mental model

Imagine an open-book exam instead of a closed-book one. Without RAG, the model answers from memory (parametric knowledge) — it may misremember dates or confuse emperors. With RAG, it's given the relevant textbook pages before answering. The retrieval step is finding the right pages; the LLM step is writing the answer.

### Key mechanics

**RAG pipeline:**

```
1. Index build:  for each document → embed → store (vector, metadata)
2. Query time:   embed(query) → cosine search → top-k docs
3. Generation:   prompt = system + context_docs + question → LLM → answer
```

**Retrieval metrics** (standard IR evaluation):

```
Precision@k = (relevant docs in top-k) / k
              "Of what I retrieved, how much was correct?"

Recall@k    = (relevant docs in top-k) / (total relevant docs)
              "Of what was correct, how much did I find?"

Reciprocal Rank (RR) = 1 / rank_of_first_relevant_doc
MRR = mean(RR) over all queries
      "On average, how high does the first correct result appear?"
```

**Parametric vs non-parametric knowledge:**

| | Parametric | Non-parametric (RAG) |
|---|---|---|
| Source | Model weights | External index |
| Update cost | Full retrain | Add docs to index |
| Hallucination risk | High for rare facts | Low if retrieval is good |
| Staleness | Frozen at training cutoff | Real-time if index is updated |

### What the code does

[rag_pipeline.py](07_statistical_inference/rag_pipeline.py):

- Builds an in-memory vector index from [knowledge_base.json](../data/knowledge_base.json)
- Runs 2 RAG Q&A demos with source citation
- Evaluates all 4 test questions from [test_questions.json](../data/test_questions.json)
- Prints P@3, R@3, and MRR aggregate metrics

**Watch for:** The "Why did the Roman Empire fall?" query has two relevant entries (`kb_001` and `kb_007`). Does the system retrieve both? If only one appears in the top-3, Recall@3 = 0.5.

### Experiment

Add a new entry to [knowledge_base.json](../data/knowledge_base.json):

```json
{
  "id": "kb_009",
  "title": "Greek Fire Invention",
  "text": "Greek fire was an incendiary weapon used by the Byzantine Empire from the 7th century CE. Its exact composition remains unknown but it burned on water, giving the Byzantines a decisive naval advantage against Arab and Russian fleets.",
  "tags": ["byzantine", "weapon", "greek_fire", "naval"]
}
```

Add a test question to [test_questions.json](../data/test_questions.json):

```json
{"question": "What weapons gave the Byzantine Empire naval superiority?", "relevant_ids": ["kb_009"]}
```

Re-run. Does the retrieval find it? What MRR does the new query contribute?

### Checkpoint questions

- [ ] Your RAG system has Precision@3 = 0.33. What does that mean practically?
- [ ] A query retrieves 3 documents but none are relevant. What is its Reciprocal Rank?
- [ ] Why would splitting `kb_001` into smaller chunks potentially *hurt* RAG performance?

---

## Concept connections

```
01 Tokenization
    └─► feeds into all LLM calls — cost and context limits start here

02 Embeddings
    └─► foundation of 04 (similarity) and 07 (RAG index)

03 Transformers
    └─► explains HOW embeddings and generations are computed internally

04 Similarities
    └─► the search engine inside 07 (RAG retrieval step)

05 Text Compression
    └─► the pre-processing step before building the 07 (RAG index)

06 Trade-offs
    └─► cross-cutting: applies to every module's model choice

07 Statistical Inference / RAG
    └─► integrates all previous concepts into one end-to-end system
```

---

## End-to-end challenge

After completing all 7 modules, build a minimal end-to-end system that answers the question:

> *"What civilizations experienced simultaneous decline in the 5th century CE?"*

Steps:
1. Use module 01 to estimate the token cost of your answer
2. Use module 02 to find civilizations that cluster near "5th century decline"
3. Use module 04 to rank events by similarity to that query
4. Use module 05 to chunk any long retrieved passages
5. Use module 07 to run a RAG query over the knowledge base
6. Use module 06 to compare the 3B vs 8B answer quality

There is no single correct answer — the exercise is to trace data through all 7 layers and understand where each concept contributes.
