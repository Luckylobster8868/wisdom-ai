# Security baseline

This document records the security boundary for the current Wisdom API. It is intentionally explicit about what is and is not protected.

## Protected administration routes

The following routes require `ADMIN_SECRET`:
- `GET /admin/agent-status`
- `GET /admin/stats`
- `POST /admin/ban/{user_id}`
- `GET /admin/kb/search`
- `POST /admin/vision_task`

Send the secret in the `X-Admin-Secret` header. The legacy `?secret=` query parameter remains accepted for compatibility, but headers are preferred because URL credentials can be recorded in access logs and browser history.

If `ADMIN_SECRET` is missing, these routes fail closed with HTTP 503. There is no built-in fallback password.

## Device-agent registration

`POST /admin/agent-register` requires `WISDOM_AGENT_SECRET` in the JSON body. If the environment variable is missing, registration fails closed. The registered URL must be an HTTP(S) URL.

The vision task proxy also requires `ADMIN_SECRET`, requires `WISDOM_AGENT_SECRET`, and limits `max_steps` to 1–10.

## Owner authentication for device control

Browser-initiated device actions are owner-gated:
- `POST /device/session` exchanges the separate `DEVICE_CONTROL_KEY` for an 8-hour signed HttpOnly cookie.
- `GET /device/session` reports whether the browser session is active.
- `DELETE /device/session` clears the browser session.
- `/chat` and `/chat/stream` reject `agent_mode=true` unless the request has a valid owner cookie or the local device process supplies `X-Device-Control-Secret` matching `WISDOM_AGENT_SECRET`.
- The local voice orb sends that header from its process environment. The frontend prompts for `DEVICE_CONTROL_KEY`; it never receives or stores `WISDOM_AGENT_SECRET`.

Configure three independent values:
- `ADMIN_SECRET` — administration
- `WISDOM_AGENT_SECRET` — backend-to-device and local-agent authentication
- `DEVICE_CONTROL_KEY` — owner browser login

All must be long, random and kept out of Git and frontend source. The browser session is same-site and intended for the same-origin frontend served by the backend. Cross-origin frontend deployments need a separately reviewed credentialed CORS configuration; do not enable wildcard credentialed CORS.

Normal chat remains available without device-control login; only device-action mode is gated.

## Remaining public API review

This owner gate protects the chat paths that can invoke the registered local device. It does **not** mean every API route is private. Continue reviewing public document/generation routes, rate limiting across multiple workers, tool execution isolation, and persistent secret management before exposing Wisdom to untrusted users.

Regex-based prompt or code filters are not a security sandbox. Any tool that executes user- or model-generated code must run in a separately constrained environment with resource limits and no ambient credentials.

## Agent tool execution

Agent tools marked `CONFIRM` now fail closed unless the caller explicitly enables confirmation. The current agent does not yet implement an interactive approval handshake, so those tools are unavailable by default.

The `execute_python` tool is marked restricted and disabled. Its current implementation uses regex filtering plus a subprocess timeout; that is not an OS-level sandbox and must not be treated as one. Re-enable it only after implementing isolated execution (separate container or equivalent), resource limits, filesystem/network isolation, and secret removal.

## Memory durability and privacy status

- Per-user session memory defaults to `./data/sessions` and can be overridden with `SESSION_MEMORY_DIR`. On ephemeral hosts, files are still lost across restarts/redeploys unless a persistent disk is mounted.
- HippoRAG supports local ChromaDB persistence and an in-process dictionary fallback. Supabase selection remains disabled in this class because its read/write operations are not implemented; configuring Supabase credentials must not be mistaken for cloud persistence.
- Session memory stores inferred profile fields and recent conversation-derived details as plaintext JSON. Treat the storage directory as sensitive, restrict filesystem access, define retention/deletion controls, and obtain appropriate user consent before production use.
- HippoRAG rebuilds its in-memory graph from persisted ChromaDB records on startup. The graph itself is still in process memory and is reconstructed from the durable vector records rather than persisted as an independent graph database.


## Provider data collection and privacy

The teacher-student collection pipeline is **disabled by default**. It can
write user prompts and model responses to local JSONL files under
`data/teacher_student/`. Those records may contain personal, confidential,
or otherwise sensitive information.

Only enable it with `TEACHER_PIPELINE_ENABLED=true` after:
- informing users what is collected and why;
- obtaining any consent required for your use case;
- defining retention and deletion procedures;
- restricting filesystem and backup access to the data directory; and
- excluding secrets, credentials, and sensitive personal data before storage.

Disabling collection prevents new examples from being queued; it does not
delete records collected previously. Existing queue and quality-log files
must be handled under the project's retention policy.

## Provider rate-limit accounting

Provider request windows count outbound attempts, including failed calls,
rather than only successful responses. This avoids under-counting quota use
when a provider returns errors or rate limits a request.


## OpenAI-compatible API access

The OpenAI-compatible `/v1/chat/completions` and `/v1/models` endpoints
are protected by a dedicated `OPENAI_COMPAT_API_KEY` secret. Configure a
strong, unique value in the deployment environment and pass it to clients
using `Authorization: Bearer <key>` or `x-api-key: <key>`.

Both endpoints fail closed:
- If the secret is missing, they return HTTP 503 and do not serve requests.
- If the supplied key is missing or incorrect, they return HTTP 401.
- Key comparison uses constant-time comparison.

Do not reuse `ADMIN_SECRET`, provider API keys, or a personal password.


## Agent progress channel

- `POST /agent/progress` requires `X-Agent-Secret` matching the configured `WISDOM_AGENT_SECRET`; there is no hardcoded fallback credential.
- `GET /agent/progress/status/{run_id}` and `GET /agent/progress/stream/{run_id}` require the same owner browser session or the local device-control header as other owner-only device routes. Progress messages can contain private task details and are not public.


## Emergency kill/restore controls

- `POST /kill` and `POST /restore` require the configured `KILL_SECRET`, preferably in the `X-Kill-Secret` header.
- If `KILL_SECRET` is missing, both routes fail closed with HTTP 503. Invalid values return HTTP 403 and are compared in constant time.
- The old `change_me` fallback has been removed. The legacy `?secret=` parameter remains temporarily supported for compatibility; use the header for new clients.


## Connected Canva actions

- `POST /images/send_to_canva` requires the owner device-control session (or local device-control secret) before using the connected Canva account. The frontend asks for the separate owner key before sending a design.
- Public image generation and editing endpoints do not automatically receive account-control privileges; connected-account actions must remain owner-gated.


## Connected integrations

- Account-backed connector operations (GitHub, Notion, Telegram, Discord, Spotify, Google, Microsoft, Vercel, Figma, Todoist, Linear, Canva, Airtable, Slack, Stripe, Supabase, Reddit, and similar integrations) require the owner device-control session.
- Connector status and OAuth initiation are owner-gated. The connector catalog and explicitly public-data lookups (weather/news/Wikipedia/market data, etc.) remain public and do not use connected personal-account credentials.
- The frontend authenticates before opening the connected-integrations panel. This prevents anonymous API callers from using tokens configured on the backend to read private account data or send messages/deployments on the owner's behalf.


## Provider-backed image operations

- Image generation, editing, style transfer, upscale, design generation and theme rendering require the owner session because they can consume configured provider credits or expose uploaded images to connected services.
- Static image style/theme metadata remains public. The frontend requests owner login before generating or upscaling images.


## Server-side project generation

- The provider-backed `/generate/project` endpoint requires the owner device-control session so anonymous callers cannot consume the deployment's configured model-provider quota.
- The frontend requests owner login before using the server-side ZIP generation fallback. Client-side ZIP creation from already-returned code remains local to the browser.


## Shared knowledge and memory mutation

- `POST /ingest` and `GET /memory/count` require the owner session. Anonymous document ingestion could poison the shared knowledge base and episodic memory; public count inspection could reveal activity in the personal assistant.


## Quantum job operations

- Quantum job submission, cancellation, status, results and job listings require the owner session. Public access is limited to static backend/task metadata.
- This prevents anonymous users from consuming configured quantum-provider resources or inspecting the owner's job history/results.


The browser UI does not fall back to normal chat after a device command is denied or owner login is cancelled. It reports that no computer action was sent, avoiding misleading success claims.
