# WISDOM

A local-first personal AI system with optional cloud models and remote compute.

WISDOM combines a provider-neutral model router with orchestration, knowledge retrieval, episodic memory, reasoning modules, and agent tools. The long-term direction is a Jarvis-like assistant that can understand context, remember user-approved information, plan tasks, and act across connected devices.

> A module being present does not prove its complete workflow is production-ready. See [WISDOM_ROADMAP.md](WISDOM_ROADMAP.md) for delivery milestones and acceptance criteria.

## Architecture

```
User -> FastAPI + Web UI -> Orchestration pipeline
                            |-- intent and task classification
                            |-- episodic memory + knowledge retrieval
                            |-- planning and reasoning
                            |-- model gateway (own model / configured providers)
                            |-- permission-aware tools
                            |-- response verification
                         -> Response + diagnostics
```

## Quick start

```bash
git clone https://github.com/Luckylobster8868/wisdom-ai.git
cd wisdom-ai
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
```

Set at least one supported real-model provider key in `.env` (for example `GROQ_API_KEY`). Optional providers and the Hugging Face Space path can be configured independently. Never commit `.env` or provider credentials.

Start the API:

```bash
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`.

## Local-first and cloud options

- **Local memory:** ChromaDB is used when installed and initialized successfully. Check logs and diagnostics to confirm the active backend; the in-memory fallback is not persistent.
- **Cloud memory:** Supabase is optional and should be enabled only when its credentials and schema are configured.
- **Model inference:** Configure one or more real providers. The optional own-model route uses a Hugging Face Space URL when configured; its availability and quota are external dependencies.
- **Remote compute:** Worker registration is not proof of inference capability. Validate a real bounded job before relying on a worker.

## Security

- Use strong, unique secrets for API, admin, and worker access.
- Set `CORS_ORIGINS` to the exact browser origins that should access the API.
- Keep agent auto-confirm disabled unless the environment is isolated and the action policy is understood.
- Do not expose development credentials or mock mode in production.

## Tests

```bash
pytest tests -q
```

See [WISDOM_ROADMAP.md](WISDOM_ROADMAP.md) for milestones and concrete acceptance criteria.