# Research Agent

An end-to-end agentic chatbot that answers research questions by fetching live data from multiple sources, analyzing it, and synthesizing a coherent answer via a local Ollama LLM.

Built to demonstrate **when and why** to use Python's three concurrency primitives — `asyncio`, `threading`, and `subprocess / ProcessPoolExecutor` — in a single realistic system.

---

## Architecture

```
User Question
      │
      ▼
┌─────────────────────────────────────────────────────────┐
│                      ORCHESTRATOR                       │
│                   orchestrator/pipeline.py              │
│                                                         │
│  [LangChain + ChatOllama]                               │
│   Step 1 ── research planner → up to 3 search queries   │
│                                                         │
│  [Concurrent retrieval + processing]                   │
│   Step 2 ── fetch fan-out ── ASYNCIO                    │
│   Step 3 ──┬── analysis_agent  ── SUBPROCESS             │
│            └── embedding_agent ── PROCESS POOL          │
│                                                         │
│  [Grounded answer + evidence review]                    │
│   Step 4 ── synthesis_chain → inline [S1] citations      │
│   Step 5 ── deterministic ID + coverage audit           │
│   Step 6 ── LLM-assisted claim support review            │
│            └── attach source bibliography                │
│                                                         │
│  [Background tasks — fire-and-forget]                   │
│   Step 7 ──┬── token_optimizer  (async, when needed)    │
│            └── memory save      (thread, non-blocking)  │
└─────────────────────────────────────────────────────────┘
      │
      ▼
  Answer + updated session state
```

---

## Concurrency Patterns

### 1. asyncio — `agents/async_fetch/fetch_agent.py`

**Why:** The topic planner produces up to three distinct search queries. The orchestrator fans those queries out concurrently; each query then fetches Wikipedia summary, Wikipedia search, and HackerNews in parallel. `asyncio.gather()` overlaps the network I/O, and results are deduplicated by URL while retaining the strongest relevance score.

**Why not threads:** `aiohttp` already speaks async natively. Using threads for async-capable I/O adds thread overhead with zero benefit.

```python
results = await asyncio.gather(
    _fetch_wikipedia_summary(session, query),
    _fetch_wikipedia_search(session, query),
    _fetch_hackernews(session, query),
    return_exceptions=True,
)
```

### 2. threading — `agents/threaded_memory/memory_agent.py`

**Why:** `sqlite3` is a synchronous library with no async API. Calling `conn.execute()` directly inside an async function **blocks the entire event loop**, freezing all other agents during the disk write.

`loop.run_in_executor(ThreadPoolExecutor)` wraps the blocking call in a Future the event loop can await without freezing. State is copied into an immutable snapshot before it is queued, and SQLite replaces the session snapshot in a transaction. A single-worker executor preserves write order. Background writes are tracked and flushed on normal CLI shutdown, including Ctrl-C.

```python
async def save_state(state):
    snapshot = snapshot_state(state)  # copy mutable state before queueing
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(_db_executor, _save_state_sync, snapshot, db_path)
```

**Memory architecture:**

| Layer | Storage | Access Pattern |
|---|---|---|
| Short-term | `ConversationState` in RAM | Instant, every turn |
| Long-term | SQLite on disk | Fire-and-forget thread write |

SQLite persists the conversation summary, messages, and fetched articles. Embedding vectors are recomputed from the restored or newly fetched articles rather than stored in the database.

### 3a. subprocess — `agents/subprocess_analysis/`

**Why:** The analysis script runs in a fully isolated OS process. Guarantees:

- A crash in the script cannot corrupt the orchestrator's state
- `asyncio.wait_for()` enforces a hard timeout; `proc.kill()` terminates it if exceeded
- In production: safely run LLM-generated or untrusted code with resource limits

```python
proc = await asyncio.create_subprocess_exec(
    sys.executable, str(_SCRIPT_PATH),
    stdin=asyncio.subprocess.PIPE,
    stdout=asyncio.subprocess.PIPE,
)
stdout, _ = await asyncio.wait_for(proc.communicate(input=payload), timeout=15)
```

### 3b. ProcessPoolExecutor — `utils/embeddings.py`

**Why:** Embedding generation is CPU-bound — matrix multiplications peg the CPU. Python's GIL means threads can only take turns on one core for CPU work.

`ProcessPoolExecutor` runs CPU work in separate Python processes. The platform's safe default multiprocessing start method is retained (not forcibly changed to `fork`), which avoids unsafe fork-after-thread initialization on macOS. The demo's hash-based vectors use a stable digest so the same text produces the same vector across process runs.

```python
with ProcessPoolExecutor(max_workers=2) as pool:
    embeddings = await loop.run_in_executor(pool, _compute_embeddings, texts)
```

---

## Token Optimization

`utils/token_optimizer.py` prevents unbounded context growth:

```
Turn 1  Turn 2  Turn 3  Turn 4  Turn 5  Turn 6
  ▼       ▼       ▼       ▼       ▼       ▼
─────────────────────────────────────────────
                                     ┌─────────┐
                                     │SUMMARIZE│  ← LLM compresses turns 1-3
                                     └─────────┘
                            summary + [Turn 4, Turn 5, Turn 6]
```

- After `N` messages (default 6), older messages are compressed into a rolling summary via an async LLM call before the turn completes
- The most recent `K` messages (default 3) are always kept verbatim
- The compacted state is snapshotted and queued for SQLite persistence on the thread executor; pending writes are flushed when the CLI exits

---

## Project Structure

```
research_agent/
├── main.py                              Entry point (interactive or --demo)
├── requirements.txt
│
├── core/
│   ├── config.py                        All tunable parameters
│   ├── models.py                        Shared dataclasses (Article, Message, …)
│   └── state.py                         In-memory session registry
│
├── agents/
│   ├── async_fetch/
│   │   └── fetch_agent.py               ASYNCIO — Wikipedia + HackerNews
│   ├── threaded_memory/
│   │   └── memory_agent.py              THREADING — SQLite short/long-term memory
│   └── subprocess_analysis/
│       ├── analysis_agent.py            SUBPROCESS — spawns the script below
│       └── analysis_script.py           Isolated analysis (runs in child process)
│
├── utils/
│   ├── embeddings.py                    PROCESS POOL — CPU-bound vector generation
│   └── token_optimizer.py              LLM summarization after N conversation turns
│
└── orchestrator/
    └── pipeline.py                      LangChain + Ollama, coordinates all agents
```

---

## Prerequisites

- **Python 3.10+**
- **Ollama** installed and running locally

```bash
# Install Ollama — https://ollama.com
curl -fsSL https://ollama.com/install.sh | sh

# Pull the default model
ollama pull llama3.2

# Ollama starts automatically; verify it's up
curl http://localhost:11434/api/tags
```

---

## Setup

```bash
# Clone / download the project
cd research_agent

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Tests

Run the deterministic unit and regression tests with:

```bash
python -m pip install -r requirements.txt pytest
python -m pytest -q
python -m compileall -q .
```

The tests cover embedding determinism (including the process-pool boundary), subprocess analysis aggregation, session-history restoration, multi-query fan-out and URL deduplication, and SQLite persistence after history compaction and during shutdown. They do not require a running Ollama server or live external APIs.

---

## Usage

### Interactive chat

```bash
python main.py
```

```
You: What is the transformer architecture?
Assistant: The transformer is a neural network architecture introduced in
"Attention Is All You Need" (Vaswani et al., 2017)...

You: How does self-attention work?
Assistant: Self-attention allows each token in the sequence to attend to
every other token...
```

### Resume a session

```bash
python main.py --session abc123
```

### Non-interactive demo (3 preset questions)

```bash
python main.py --demo
```

Fires three questions about transformers, showing the full pipeline including token optimization.

---

## Configuration

All knobs are in `core/config.py`:

| Parameter | Default | Effect |
|---|---|---|
| `ollama_model` | `llama3.2` | Any model you've pulled with `ollama pull` |
| `summarize_after_n_messages` | `6` | Token optimization threshold |
| `keep_recent_n_messages` | `3` | Messages kept verbatim after compression |
| `subprocess_timeout_seconds` | `15` | Hard kill for analysis script |
| `embedding_workers` | `2` | ProcessPoolExecutor workers |
| `fetch_timeout_seconds` | `8` | Per-source HTTP timeout |

---

## Concurrency Decision Reference

| Situation | Primitive used |
|---|---|
| Network / API calls (async library) | `asyncio` |
| Sync library blocking the event loop | `threading` + `run_in_executor` |
| Isolated / sandboxed code execution | `subprocess` |
| CPU-bound work (numpy, model inference) | `ProcessPoolExecutor` |
| Background task (non-blocking) | `asyncio.create_task()` |


## Citation and Evidence Checks

The synthesis stage receives retrieved articles with stable source IDs (`[S1]`, `[S2]`, etc.) and is instructed to cite factual claims inline using only those IDs. The final response includes a bibliography containing the exact retrieved article titles, source names, and URLs.

A deterministic citation audit checks that referenced IDs exist in the current source set and flags substantive answer sentences without citations or with unknown IDs. This validates citation-reference integrity and coverage only; it does **not** prove semantic entailment between a claim and its cited article.

A second LLM-assisted review pass splits the answer into factual claims and labels each as **supported**, **unsupported**, or **uncertain** against the retrieved source text. A supported assessment must include a verbatim evidence excerpt; the parser checks that the excerpt occurs in one of the cited source texts and downgrades the assessment to uncertain if the source ID or exact excerpt is missing or invalid. This checks quote provenance, not semantic entailment: a real excerpt may still fail to support the full claim. If the review call fails or returns malformed output, the answer clearly reports that the review is unavailable. This pass uses the same local model as synthesis, so it is a review signal, not independent fact-checking; the model can still miss contradictions or overstate support.

The deterministic citation and claim-review parsers are covered by offline unit tests and do not require Ollama or live external APIs. The end-to-end review pass does require a working Ollama model and adds one additional model inference.
