# EffortGate

**EffortGate** is an OpenAI-compatible AI gateway (proxy) that sits between your coding tools (Cursor, Continue.dev, Aider, or any OpenAI SDK app) and LLM providers (OpenAI, Anthropic, Gemini, etc.).

Its goal is simple: **stop wasting tokens on easy tasks, prevent `429 Too Many Requests` quota crashes, and automatically scale up to multi-step planning for complex engineering work.**

---

## Why EffortGate?

When you use an AI coding assistant, every request—whether it's `"fix a typo"` or `"refactor our entire auth pipeline"`—normally gets sent with the full chat history to the most expensive model. That burns tokens, hits rate limits, and costs more than it should.

EffortGate solves this by inspecting each incoming request in milliseconds before forwarding it via **LiteLLM**.

---

## How It Works (Request Flow)

```text
Your IDE / App (OpenAI SDK)
        │
        ▼
  POST /v1/chat/completions
        │
        ├──► 1. Effort Classifier ──► Scores prompt into FAST, NORMAL, or AGENT
        ├──► 2. Context Budgeter  ──► Trims bloated chat history for FAST/NORMAL tasks
        ├──► 3. Tier Model Router ──► Picks the right model (e.g. gpt-4o-mini vs claude-3-5-sonnet)
        ├──► 4. Quota Limiter     ──► Enforces per-user RPM/RPD/TPM + upstream 429 cooldowns
        │
        ▼
  FAST / NORMAL ──► Direct LiteLLM call (streaming SSE or JSON)
  AGENT         ──► Multi-Step DAG Plan → Execute → Verify → Synthesize Loop
```

---

## Key Features

### 1. Zero-Cost Effort Classification (`effortgate/classifier.py`)
Classifies prompts into three tiers using fast local heuristics (word count, keywords, file paths, conversation history), with an optional micro-model fallback only for ambiguous prompts:
- **`FAST`**: Quick fixes, typos, small edits.
- **`NORMAL`**: Standard single-turn coding questions and explanations.
- **`AGENT`**: Multi-file refactors, architecture changes, migrations, or complex debugging.

### 2. Dynamic Context Budgeting (`effortgate/budget.py`)
- Keeps your system prompt and latest turns intact while trimming older middle conversation history based on the tier (`FAST`: 8,000 chars, `NORMAL`: 32,000 chars, `AGENT`: 64,000 chars).
- Can cut token usage by **~69%** on long IDE chats for `FAST` tasks.

### 3. Tier-Based Model Routing & Overrides (`effortgate/config.py`, `effortgate/router.py`)
- Automatically routes requests to the right model per tier when `AUTO_ROUTING=true`:
  - `FAST` → `openai/gpt-4o-mini`
  - `NORMAL` → `openai/gpt-4o` (or your requested model)
  - `AGENT` → `anthropic/claude-3-5-sonnet`
- Response headers report what happened: `X-EffortGate-Tier`, `X-EffortGate-Routed-Model`, and `X-EffortGate-Model-Locked`.
- **Client Overrides**:
  - Force a tier in your prompt: `!fast <prompt>`, `!normal <prompt>`, or `!agent <prompt>`.
  - Keep your exact requested model: send header `X-EffortGate-Lock-Model: true` (or `lock_model: true` in the JSON body).

### 4. Hardened Rate Limiter & Quota Isolation (`effortgate/limiter.py`)
- **Per-User / Per-Key Isolation**: Tracks RPM, RPD, and TPM separately per `X-User-Id` header, hashed API key, or client IP so one user cannot exhaust everyone's quota.
- **Upstream Header Sync (`sync_headers`)**: Reads provider `Retry-After` and `x-ratelimit-remaining-requests` headers to trigger local cooldowns before wasting network calls.
- **Redis with Automatic Fallback**: Uses Redis sliding windows when `REDIS_URL` is set, and automatically falls back to a thread-safe in-memory limiter if Redis goes down.

### 5. Multi-Step `AGENT` DAG Execution Loop (`effortgate/agent_loop.py`)
- Generates a structured **Directed Acyclic Graph (DAG)** plan (`AgentPlan` / `AgentStep` with `plan`, `action`, `verification`, `synthesis` phases) and validates it against cycles and step limits.
- Executes steps in dependency order while chaining results from earlier steps.
- Streams live OpenAI-compatible SSE progress markers (`[Step 1/3 Executing...]`, `[Step 1/3 Complete]`) before synthesizing the final response.
- Enforces safety boundaries (`max_steps=5`, `timeout_seconds=120.0`).

---

## Quickstart

### 1. Install & Configure
```bash
git clone https://github.com/soham1228/Effort_Gate.git
cd Effort_Gate
pip install -e .[dev]
cp .env.example .env
```
Add your provider API key(s) (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`) to `.env`, or pass them per request via the `Authorization: Bearer <key>` header.

### 2. Run the Gateway
```bash
# Via CLI
effortgate --port 8000

# Or via Python module
python -m effortgate.server --port 8000
```

### 3. Connect Your Tools
Point any OpenAI-compatible client to `http://localhost:8000/v1`:
- **OpenAI Python SDK**:
  ```python
  from openai import OpenAI
  client = OpenAI(base_url="http://localhost:8000/v1", api_key="sk-...")
  ```
- **Cursor**: *Settings → Models → OpenAI API Base URL* → `http://localhost:8000/v1`
- **Continue.dev**: Set `apiBase: "http://localhost:8000/v1"` in `~/.continue/config.json`
- **Aider**: `aider --openai-api-base http://localhost:8000/v1`

### 4. Run Tests
```bash
python -m pytest
```
