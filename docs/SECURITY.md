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

## Required deployment configuration

Set long, random, independent values for:
- `ADMIN_SECRET`
- `WISDOM_AGENT_SECRET`

Do not commit real secrets to Git, paste them into issues, or expose them in frontend JavaScript. Rotate them if they have ever been shared publicly.

## Known follow-up work

This change hardens the admin and device-agent routes only. It does **not** establish that every public API route is authenticated. In particular, review the OpenAI-compatible `/v1` endpoints, chat/generation routes, CORS policy, rate limiting across multiple workers, tool execution isolation, and persistent secret management before exposing Wisdom to untrusted users.

Regex-based prompt or code filters are not a security sandbox. Any tool that executes user- or model-generated code must run in a separately constrained environment with resource limits and no ambient credentials.

## Agent tool execution

Agent tools marked `CONFIRM` now fail closed unless the caller explicitly enables confirmation. The current agent does not yet implement an interactive approval handshake, so those tools are unavailable by default.

The `execute_python` tool is marked restricted and disabled. Its current implementation uses regex filtering plus a subprocess timeout; that is not an OS-level sandbox and must not be treated as one. Re-enable it only after implementing isolated execution (separate container or equivalent), resource limits, filesystem/network isolation, and secret removal.

## Memory durability and privacy status

- The per-user session memory currently defaults to `/tmp/wisdom_sessions`. On ephemeral hosts (including typical free web-service instances), this is not durable across restarts or redeploys. Configure a persistent volume or implement a real shared database before promising cross-restart memory.
- HippoRAG currently supports local ChromaDB persistence and an in-process dictionary fallback. Supabase selection was disabled in this class because its read/write operations were not implemented; configuring Supabase credentials must not be mistaken for cloud persistence.
- Session memory stores inferred profile fields and recent conversation-derived details as plaintext JSON. Treat the storage directory as sensitive, restrict filesystem access, define retention/deletion controls, and obtain appropriate user consent before production use.
- The graph index in HippoRAG is currently in process memory; it is not reconstructed from ChromaDB on startup. Graph expansion therefore does not yet provide durable cross-restart relationships.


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
