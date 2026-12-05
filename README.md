# WISDOM

A private, local-first personal AI assistant: FastAPI backend, browser frontend, optional local Windows
agent, local memory (ChromaDB + SQLite), multi-provider routing, and a privacy gateway that decides what is
allowed to leave your machine. See [`WISDOM_ROADMAP.md`](WISDOM_ROADMAP.md) for direction and
[`STATE.md`](STATE.md) for what has actually been verified.

## How a request flows

```
User message
  → input guard → domain/intent → knowledge base + reasoning → memory retrieval → planner
  → prompt assembly   (memory/history/profile are wrapped as PRIVATE blocks)
  → AIRouter ── privacy gateway ──►  1. your own model  (Ollama / llama.cpp: sees private context)
                                     2. your remote workers / HF Space  (no private context)
                                     3. cloud APIs  (only with consent; redacted; no private context)
  → symbolic verifier → output guard → real-time learning (private answers never become training data)
```

## Quick start (local, no cloud keys)

```bash
git clone https://github.com/Luckylobster8868/wisdom-ai && cd wisdom-ai
pip install -r requirements.txt
cp .env.example .env            # set API_KEYS, ADMIN_SECRET, KILL_SECRET
# install Ollama (ollama.com), then:
ollama pull qwen3:4b && ollama pull qwen3:8b
uvicorn backend.main:app --port 8000      # open http://localhost:8000
```

`.env` essentials for the private setup:

```bash
CLOUD_INFERENCE_POLICY=consent        # local_only | consent | open
CLOUD_CONSENT_DEFAULT=false
SELF_HOSTED_LLM_URLS=http://127.0.0.1:11434/v1
SELF_HOSTED_LLM_FAST=qwen3:4b
SELF_HOSTED_LLM_SMART=qwen3:8b
```

The UI has a small bottom-left switch: **🔒 Local only** / **☁ Cloud models: ON**. API clients can send
`X-Wisdom-Cloud-Consent: allow` per request. `local_only` can never be overridden by a request.

Always-on free hosting, step by step: [`docs/FREE_24x7_MODEL_HOSTING.md`](docs/FREE_24x7_MODEL_HOSTING.md).

## Privacy model

| Where the prompt goes | Private memory | Secrets / PII | Needs consent |
|---|---|---|---|
| Your machine / tailnet (`self_hosted`) | included | as typed | no |
| Your public-hostname server, own HF model, Kaggle/Lightning nodes | withheld | redacted | no |
| Groq / Gemini / OpenRouter / Together / Cerebras | withheld | redacted | **yes** |

Also: voice audio (`/transcribe`) needs consent; answers produced with private context are not saved as
training data (`TRAIN_ON_PRIVATE=false`); `GET /providers` shows metadata-only privacy counters.
Known remaining bypasses are listed in `WISDOM_ROADMAP.md` and enforced by a test.

## Useful endpoints

```
GET  /health                   service health
GET  /providers                routing status incl. privacy + self-hosted reachability (auth)
POST /chat, /chat/stream       chat (SSE)
POST /ingest                   add to local memory + knowledge base
POST /v1/chat/completions      OpenAI-compatible endpoint (auth)
GET  /admin/nra-shadow         NRA-X shadow diagnostics (admin)
```

## Tests

```bash
pytest tests -q
python scripts/bench_local_llm.py --url http://127.0.0.1:11434/v1 --model qwen3:4b
```

## Isolated NRA-X telemetry shadow (default off)

`NRA_ENABLED=false` / `NRA_SHADOW_ENABLED=false`. Observes numeric operational signals only; never touches
prompts, `AIRouter`, memory or answers. Benchmark: `python benchmarks/nra_telemetry_benchmark.py --seed 42`.
