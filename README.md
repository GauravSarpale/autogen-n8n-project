# AutoGen LinkedIn Content Microservice (FastAPI + Ollama + n8n)

A lightweight microservice that orchestrates a 3-agent **AutoGen** pipeline (`IdeaBrainstormer` → `DraftWriter` → `HashtagPicker`) backed by a local **Ollama** model (`gemma4:12b`). It exposes a clean `POST /linkedin` REST API designed to be called directly from **n8n** workflows.

---

## Project Structure

```text
autogen-n8n-project/
├── src/
│   └── autogen_n8n_project/
│       ├── __init__.py
│       ├── multiagent_create_post.py      # FastAPI microservice & AutoGen pipeline
│       └── multiagent_create_post.ipynb   # Interactive notebook
├── screenshots/                           # Setup & workflow screenshots
├── .env.example                           # Environment variable template
├── .gitignore
├── .python-version
├── N8N_AutogenFlow.json                   # Importable n8n workflow
├── project_write_up.doc                   # Project write-up & design notes
├── pyproject.toml
├── README.md
└── uv.lock
```

---

## How It Works

Each request to `POST /linkedin` spins up an isolated **round-robin GroupChat** (`max_round=4`) so concurrent calls never leak state:

1. **`IdeaBrainstormer`** — Generates 3 concise LinkedIn content angles for the given brand and tone.
2. **`DraftWriter`** — Picks the strongest angle, writes a draft under `max_words`, and assigns a `1–10` confidence score with a one-sentence reason.
3. **`HashtagPicker`** — Selects relevant, non-spammy hashtags and emits the `PIPELINE_DONE` termination sentinel.

The FastAPI service executes the synchronous AutoGen chat in a worker thread (`asyncio.to_thread`) guarded by an `asyncio.Semaphore` (`MAX_CONCURRENT_RUNS`) to protect local Ollama from overload.

---

## Prerequisites

- **Python** (virtual environment managed via `uv` or `pip`)
- **Ollama** running locally with `gemma4:12b` pulled:
  ```bash
  ollama pull gemma4:12b
  ```
- **n8n** (optional, via Docker Desktop or local CLI)

---

## Setup

1. **Install dependencies** (using `uv` or `pip` inside `.venv`):
   ```bash
   uv sync
   # or
   pip install "fastapi[standard]" httpx autogen openai
   ```

2. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Defaults in `.env.example`:
   ```env
   OLLAMA_BASE_URL=http://127.0.0.1:11434
   OLLAMA_MODEL=gemma4:12b
   OLLAMA_NUM_CTX=4096
   OLLAMA_API_KEY=ollama
   OLLAMA_TIMEOUT_SEC=180

   MAX_CONCURRENT_RUNS=2
   HOST=0.0.0.0
   PORT=8000
   ```

---

## Running the Service

Start the FastAPI server with Uvicorn:

```bash
uvicorn autogen_n8n_project.multiagent_create_post:app --app-dir src --host 0.0.0.0 --port 8000
```

Or run directly with Python:

```bash
PYTHONPATH=src python src/autogen_n8n_project/multiagent_create_post.py
```

---

## API Reference

### `GET /healthz`
Verifies the service is up and checks Ollama reachability:
```bash
curl -s http://127.0.0.1:8000/healthz | jq
```

### `POST /linkedin`
Generates LinkedIn content angles, a draft, a confidence score, and hashtags.

**Request Body** (`brand`, `topic`, and `tone` are required):
| Field | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `brand` | `string` | Yes | — | Brand or company name |
| `topic` | `string` | Yes | — | Subject of the LinkedIn post |
| `tone` | `string` | Yes | — | Desired voice (e.g., `"direct, practical"`) |
| `max_words` | `integer` | No | `120` | Draft word limit (`30–500`) |
| `hashtag_count` | `integer` | No | `5` | Number of hashtags (`1–15`) |
| `include_transcript` | `boolean` | No | `false` | Include raw agent conversation |

**Example Request**:
```bash
curl -s -X POST http://127.0.0.1:8000/linkedin \
  -H "Content-Type: application/json" \
  -d '{
    "brand": "IncidentPulse",
    "topic": "Launching an AI incident triage assistant",
    "tone": "direct, practical"
  }' | jq
```

**Example Response**:
```json
{
  "ideas": [
    "Angle 1: The Alert Fatigue Cure",
    "Angle 2: Reducing MTTR (Mean Time to Resolution)",
    "Angle 3: Giving On-Call Engineers Their Nights Back"
  ],
  "draft": "Stop letting false positives drain your team's energy...",
  "confidence_score": 9.0,
  "confidence_reason": "It targets a high-pain daily problem with a clear, no-fluff solution.",
  "hashtags": ["#AlertFatigue", "#IncidentResponse", "#SRE", "#DevOps", "#AI"],
  "model": "gemma4:12b",
  "transcript": null
}
```

---

## n8n Integration

Import `N8N_AutogenFlow.json` into n8n. The workflow triggers on a schedule, calls `POST /linkedin`, logs runs into the `log_runs` data table, checks `confidence_score`, and sends a Slack message for review.

### Docker Networking Note
If n8n is running inside **Docker**, `127.0.0.1` refers to the container itself, not your host machine. Set the HTTP Request node URL to:
```text
http://host.docker.internal:8000/linkedin
```
*(On Linux Docker, add `--add-host=host.docker.internal:host-gateway` when starting the container.)*

Also ensure the HTTP Request node's **Timeout** is set high enough (e.g., `180000`–`300000` ms) to accommodate local LLM inference.
