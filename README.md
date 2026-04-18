# ShopWave Autonomous Support Agent

> Autonomous customer support ticket resolution with confidence-gated reasoning and chaotic error handling.

The ShopWave Agent is a Python-based autonomous support system that reads incoming tickets, classifies them by urgency and category, performs structured ReAct reasoning (Reasoning + Acting), and takes actions — refunds, replies, or escalations — only when a mathematical confidence score exceeds a threshold of 0.6. All read operations are wrapped in hostile chaos injection (timeouts, 500s, malformed JSON) to test system resilience.

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.11+ |
| Local LLM | Minimax 2.7 via **Ollama** (`http://localhost:11434`) |
| Production LLM | **Google Gemini 2.0** via `google-genai` SDK |
| Concurrency | `concurrent.futures.ThreadPoolExecutor` |
| Chaos / Resiliency | Hostile API mocks — 15% timeout, 5% 500, 5% malformed |
| Retry | Exponential backoff (2s → 4s → 8s), 3-attempt budget |
| Orchestration | `main.py` — concurrent executor, DLQ, audit logger |

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Environment Variables

Create a `.env` file in the root directory (copy from `.env.example`):

```bash
cp .env.example .env
```

Then edit `.env` and add your Google Gemini API key:

```bash
GEMINI_API_KEY="your_actual_api_key_here"
ENV="local"
```

> **Important:** Never commit `.env` to version control — it is listed in `.gitignore`.

### 3. Start Ollama (local development only)

```bash
ollama serve
ollama pull minimax-2.7
```

### 4. Run the agent

```bash
# Local development (Minimax 2.7 via Ollama)
ENV=local python main.py

# Production (Google Gemini 2.0 — requires GEMINI_API_KEY in .env)
ENV=prod python main.py
```

> **Note:** `ENV` defaults to `local` if unset.

---

## Usage

### Single-command run

```bash
ENV=local python main.py
```

This loads all 20 tickets from `tickets.json`, dispatches them concurrently across 10 workers, retries hostile failures up to 3 times with exponential backoff, writes completed tickets to `audit_log.json`, and routes permanently failed tickets to `dead_letter_queue.json`.

### Output files

| File | Description |
|---|---|
| `audit_log.json` | All resolved/escalated tickets with full classification, confidence scores, and action traces |
| `dead_letter_queue.json` | Tickets that exhausted 3 retries — raw ticket data + full traceback for manual review |

### Exit codes

- `0` — all tickets resolved or escalated cleanly
- `1` — one or more tickets routed to the dead-letter queue

---

## Architecture

```
tickets.json
    │
    ▼
main.py  (ThreadPoolExecutor — 10 concurrent workers)
    │  retry loop: 3 attempts, exponential backoff
    ▼
agent.py  (ReAct loop per ticket)
    │
    ├── classify_ticket()     ← Triage: urgency / category / resolvability
    ├── ReAct loop
    │     get_customer → get_order → check_refund_eligibility → [write actions]
    │     calculate_confidence()  ← confidence < 0.6 → mandatory escalate
    └── write actions: issue_refund / send_reply / escalate
              │
              ▼
        tools.py  (hostile mocks on all read tools)
              │
              ▼
        audit_log.json  or  dead_letter_queue.json
```

---

## Docker

The project is containerized for production readiness.

```bash
# Build and run locally (audit/DLQ output saved to host volume)
docker-compose up

# Run against production Gemini 2.0
ENV=prod docker-compose up
```

### Manual Docker run

```bash
docker build -t shopwave-agent .
docker run --rm -e ENV=local -v $(pwd):/app shopwave-agent
```

See `Dockerfile` and `docker-compose.yml` for details.