# WISDOM Project State

This file records verified engineering, testing, security, and research integration status in the local repository. Statements below separate directly executed local verification from unverified external services.

## Current Architecture & Security Status

- **Backend / API Auth & Hardening:** Fail-closed API auth (`REQUIRE_API_KEY`, `OPENAI_COMPAT_REQUIRE_AUTH`), admin/kill secrets (`ADMIN_SECRET`, `KILL_SECRET`), device/node HMAC & registration secrets, HttpOnly signed session cookies with CSRF protections, SSRF URL & DNS-pinning validation on external fetches and compute node registration, and centralized provider routing via `backend/providers/router.py` (`AIRouter`).
- **Telemetry & Monitoring:** Thread-safe `MetricsStore` in `monitoring/logger.py` with HTTP middleware instrumentation (`mark_http_start` / `mark_http_end`) feeding non-blocking fixed-interval HTTP snapshots (`snapshot_interval`) alongside local non-blocking compute-node count and process RSS reads.
- **NRA-X Shadow Telemetry (Phase 2):**
  - Vendored verbatim core package: `backend/cognition/nra_x/` (14 pure `numpy` algorithm files).
  - Isolated adapter & background sampler: `backend/cognition/nra_adapter.py` (`NRATelemetryShadowAdapter`, `NRATelemetrySampler`).
  - Admin inspection endpoint: `GET /admin/nra-shadow` (protected by `_require_admin`).
  - Feature flags: `NRA_ENABLED=false` and `NRA_SHADOW_ENABLED=false` by default in `backend/config.py` and `.env.example` (both must be `true` to activate shadow sampling).
  - Hard boundary: `AIRouter`, `HippoRAG`, `SentientPipelineV2`, planners, and tools remain untouched; shadow mode never alters user-facing responses.

## Verified Checks (Local Docker + WSL Ubuntu 24.04 Python 3.12.3)

- **Automated Test Suite (`pytest tests -v --tb=short`):** `60/60` passed (covers existing security, auth, SSRF, router, OpenAI-compat, node registry, session, worker suites, plus `tests/test_nra_shadow_adapter.py` including causal normalization and regime tests).
- **Syntax & Dependency Consistency:** `python -m compileall` across `backend`, `monitoring`, `benchmarks`, `tests`, and `memory`; `pip check` clean.
- **Docker Build (`wisdom-ai:local`):** Rebuilt with ChromaDB's default `all-MiniLM-L6-v2` ONNX embedder pre-baked into the image layer (`Dockerfile`), eliminating cold-start `/ingest` timeouts.
- **Live Local Container & Frontend Verification (`wisdom-live` at `http://localhost:8000`):**
  - FastAPI backend started cleanly (`200 OK` on `/health`, ChromaDB HippoRAG memory online, `local_mock` explicit fallback available in non-production).
  - Real Chromium browser verification confirmed `/` -> `/static/index.html` load, `online` badge, `#wisdomApiKeyInput` -> `POST /auth/session` HttpOnly session exchange, and live `POST /chat/stream` SSE chat interaction with zero console errors.
  - End-to-end HTTP smoke test verified fail-closed auth (`401`/`403`), `/ingest` + ChromaDB/SQLite recall, SSRF IP/scheme rejection on `/nodes/register`, node register/heartbeat/list/deregister lifecycle, `/chat`, `/chat/stream`, `/v1/chat/completions`, `/metrics`, `/admin/nra-shadow` (`active: false`), and `/auth/logout`.

## Known Limitations & External Dependencies

1. **External LLM Providers:** Cloud LLM calls (`GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `TOGETHER_API_KEY`, `CEREBRAS_API_KEY`) require valid API keys; local demonstration uses explicit opt-in `WISDOM_LOCAL_MOCK_LLM=true` fallback (refused when `ENVIRONMENT=production`).
2. **External Persistence & Cloud Hosting:** Live Supabase RLS persistence, Render cloud deployment, and remote GPU inference workers remain unverified here because external credentials/GPU hosts are not attached locally; local ChromaDB + SQLite are used instead.
3. **NRA-X Research Status (Frozen Shadow-Only):** Kept isolated and default-disabled (`NRA_ENABLED=false`, `NRA_SHADOW_ENABLED=false`). Causal normalization was added behind `NRA_NORM_MODE`; multi-seed synthetic testing (`benchmarks/phase25_synthetic_study.py`) showed improved outlier resilience for `robust` mode but high centroid-switching noise on stationary signals (`~205–266` regime events per 500 steps), so active control remains off.

## Privacy Gateway & Self-Hosted Models (December 2026)

Added: `backend/privacy/gateway.py`, `backend/providers/local_llm.py`, router integration, consent switch in the UI,
`/transcribe` gating, training-data scrubbing, `scripts/bench_local_llm.py`, `deploy/oracle/setup.sh`,
`docs/FREE_24x7_MODEL_HOSTING.md`. Apply to another checkout with `python apply_privacy_patch.py` (idempotent).

**Verified here:** `tests/test_privacy_gateway.py` (20 tests) and `tests/test_no_direct_provider_calls.py`;
full suite `80 passed`, 1 failure (`test_hipporag_keeps_chromadb_when_supabase_env_configured`) caused by
`chromadb` not being installed in the review sandbox (the same test fails on the untouched tree there; it passed in the
Docker/WSL run recorded above). HTTP smoke test against a fake OpenAI-compatible server: private memory reached only the
self-hosted endpoint, reasoning→big model, planning→small model, local-down + no consent → explicit block, no silent cloud fallback.

**Not verified:** a real model on real hardware, Oracle/Tailscale setup script, Render deploy, browser UI of the new switch.

**Behaviour changes:** default policy is `consent`; `render.yaml` sets `CLOUD_CONSENT_DEFAULT=true` so the hosted demo still
answers (prompts sanitized) — set it to `false` once a self-hosted endpoint is reachable. `/transcribe` is blocked without consent.

**Known bypasses:** `wisdom_agent.py`, `vision_module.py`, `task_verifier.py`, `command_learner.py`, `startup_greeting.py`,
`backend/multimodal/processor.py` call cloud providers directly (allowlisted in the guard test; shrink the list).
