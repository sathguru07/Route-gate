# RouteGate
**Project under progress**
**OpenAI-compatible adaptive LLM proxy, cost-router, and telemetry gateway with self-healing contextual bandits.**

RouteGate sits between your application and your LLMs (local models like Ollama and cloud frontier APIs like OpenAI). Instead of sending every prompt to an expensive cloud API—or manually switching endpoints—RouteGate automatically routes simple prompts to a free **local** model, escalates complex prompts to a **frontier** model, caches deterministic answers, falls back automatically on upstream failures, and learns from user feedback over time.

---

## Key Features

- **Drop-In OpenAI Compatibility (`POST /v1/chat/completions`)**
  - Supports both standard JSON responses and Server-Sent Events (`stream: true`) streaming with pass-through OpenAI parameters.
- **Multi-Mode Routing (`x-routegate-tier`)**
  - **`auto` (default):** Heuristic complexity router scoring prompts (`0.0–1.0`) using code detection, reasoning keywords, prompt length, conversation depth, tool calling, structured JSON output, multimodal inputs, and `max_tokens`.
  - **`bandit`:** SQLite-persisted **UCB1 contextual bandit** across `low`, `medium`, and `high` complexity buckets that balances user quality feedback against a configurable frontier cost penalty.
  - **`local` / `frontier`:** Explicit manual override via header or query parameter.
- **Feedback Loop & Observability**
  - Every response returns `x-routegate-request-id`, `x-routegate-tier-used`, `x-routegate-route-reason`, and `x-routegate-route-score`.
  - Rate any response via `POST /v1/feedback` (`score: 0.0–1.0`) to train the contextual bandit in real time.
  - Dry-run routing decisions without calling an LLM using `POST /v1/route/preview`.
- **Resilience & Exact-Match Caching**
  - SQLite response cache with TTL for deterministic (`temperature == 0`, non-streaming) requests (`x-routegate-cache: HIT | MISS`, bypassable via `x-routegate-cache: false`).
  - Optional automatic tier fallback (`local ↔ frontier`) on upstream `429`, `502`, `503`, or `504` errors (`ENABLE_FALLBACK=true` or `x-routegate-fallback: true`).
- **SQLite Telemetry (`routegate.db`)**
  - Logs timestamp, `request_id`, model, tier, TTFT (ms), total latency (ms), prompt/completion tokens, estimated USD cost, status code, cache hit, fallback flag, route reason, complexity bucket, and feedback score.

---

## Architecture

```mermaid
flowchart LR
    Client["Client / OpenAI SDK"] --> API["FastAPI Gateway\nPOST /v1/chat/completions"]
    API --> Cache{"SQLite Cache\n(temp == 0)"}
    Cache -- HIT --> Client
    Cache -- MISS --> Router{"Router\n(auto | bandit | explicit)"}
    Router --> Local["LocalProvider\n(Ollama / Local v1)"]
    Router --> Frontier["FrontierProvider\n(OpenAI / Cloud v1)"]
    Local -. "502/504 Fallback" .-> Frontier
    Frontier -. "429/502 Fallback" .-> Local
    Local --> Telemetry["SQLite Telemetry\n(routegate.db)"]
    Frontier --> Telemetry
    Client -- "POST /v1/feedback" --> Bandit["UCB1 Bandit Arms\n(bandit_arms table)"]
    Bandit --> Router
```

---

## Project Structure

```text
Route-gate/
├── .env.example
├── pyproject.toml
├── requirements.txt
├── src/routegate/
│   ├── main.py                  # FastAPI app, endpoints, routing, caching & fallback
│   ├── config.py                # Pydantic v2 BaseSettings (.env configuration)
│   ├── schemas.py               # OpenAI-compatible & feedback Pydantic v2 models
│   ├── providers/
│   │   ├── base.py              # Shared httpx.AsyncClient HTTP & SSE streaming adapter
│   │   ├── local.py             # Local OpenAI-compatible / Ollama adapter
│   │   └── frontier.py          # Frontier API adapter (Bearer auth + stream usage)
│   ├── routing/
│   │   ├── heuristic.py         # Rule/heuristic prompt complexity scorer
│   │   └── bandit.py            # SQLite-backed UCB1 contextual bandit router
│   ├── cache/
│   │   └── sqlite_cache.py      # Exact-match SHA-256 SQLite cache with TTL
│   └── telemetry/
│       ├── pricing.py           # Per-1M-token USD cost estimator (local = $0.0)
│       └── logger.py            # Async SQLite telemetry logger, migrations & /v1/stats
└── tests/                       # 28 pytest unit & integration tests (MockTransport)
```

---

## Quick Start

### 1. Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Configure Environment
```powershell
Copy-Item .env.example .env
```
Edit `.env` with your local LLM URL (defaults to Ollama at `http://localhost:11434/v1`) and your `FRONTIER_API_KEY`.

### 3. Run Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 4. Start the Server
```powershell
$env:PYTHONPATH="src"; .\.venv\Scripts\uvicorn.exe routegate.main:app --reload
```
Open **`http://127.0.0.1:8000/docs`** to test all endpoints interactively in Swagger UI.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat completions (JSON & SSE streaming) |
| `POST` | `/v1/route/preview` | Dry-run the router to inspect chosen tier, score, and signals |
| `POST` | `/v1/feedback` | Submit a quality score (`0.0–1.0`) for a `request_id` to train the bandit |
| `GET` | `/v1/stats` | Aggregate telemetry (requests, local/frontier split, cache hits, TTFT, USD cost) |
| `GET` | `/v1/bandit/stats` | Learned UCB1 arm statistics (`pulls`, `reward_sum`, `mean_reward`) per bucket |
| `GET` | `/health` | Service health check and version |

### Custom Headers

| Header | Values | Purpose |
|---|---|---|
| `x-routegate-tier` | `auto` \| `bandit` \| `local` \| `frontier` | Select routing mode (also supported as query param) |
| `x-routegate-cache` | `true` \| `false` | Enable or bypass exact-match caching per request |
| `x-routegate-fallback` | `true` \| `false` | Enable or disable automatic tier fallback per request |

---

## Example Usage (PowerShell)

**Preview how RouteGate will route a prompt (no API key needed):**
```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/v1/route/preview" `
  -ContentType "application/json" `
  -Body '{"model":"auto","messages":[{"role":"user","content":"Debug and optimize this SQL query step by step"}]}'
```

**Send a chat completion using the adaptive bandit router:**
```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/v1/chat/completions" `
  -Headers @{ "x-routegate-tier" = "bandit" } `
  -ContentType "application/json" `
  -Body '{"model":"auto","messages":[{"role":"user","content":"Hello!"}]}'
```

**Submit feedback for a response:**
```powershell
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/v1/feedback" `
  -ContentType "application/json" `
  -Body '{"request_id":"<x-routegate-request-id>","score":1.0}'
```

---

## License

MIT — see [LICENSE](LICENSE).

- Planning shadow-billing evaluation suite for auto-routing benchmarks.
