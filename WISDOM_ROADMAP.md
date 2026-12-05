# WISDOM — Product Roadmap

## Product direction

WISDOM is intended to be a Jarvis-like personal AI system: local-first and privacy-conscious, with optional cloud models and remote compute when they add capability. It should understand context, remember user-approved information, plan work, use tools with appropriate permission, and operate across connected devices.

This roadmap separates implemented foundations from capabilities that still need end-to-end proof. A module existing in the repository is not, by itself, proof that the complete user workflow works.

## Current GitHub baseline

The current `main` branch contains a FastAPI application and browser frontend, multi-provider routing (including an optional Hugging Face Space path), orchestration and reasoning modules, knowledge-base and episodic-memory code, agent tools, and device/compute integration code.

The GitHub `main` branch is behind the more recent local work described in the December 2026 project handoff. The latest locally tested source must be synchronized into GitHub before treating the local Docker/test report as evidence for this branch.

## Target architecture

1. **Model gateway** — One provider-neutral interface for hosted and local models. Prefer the user's own hosted model when healthy and within quota; otherwise route by task capability, provider health, latency, and rate limits. Expose provider/model/fallback diagnostics. Never label mock output as real inference.
2. **Cognition and orchestration** — Keep the existing pipeline as coordinator for intent detection, context assembly, planning, tool selection, verification, and synthesis. Treat heuristic modules as supporting signals, not proof of human-like understanding. Keep NRA-X limited to numerical telemetry prediction unless separate language-task evidence supports another role.
3. **Memory and privacy** — Local persistent memory by default; cloud memory opt-in. Separate episodic conversations, user-approved facts, project knowledge, and operational telemetry. Provide inspect/export/delete controls. Do not train on private conversations without explicit opt-in and redaction.
4. **Tools and actions** — Tools declare permissions and risk levels. Read-only actions run within configured limits. File writes, shell execution, external messages, purchases, and destructive actions require explicit approval. Keep auditable traces without logging secrets.
5. **Device and remote compute** — A local device agent uses only explicitly granted capabilities. Remote workers authenticate, heartbeat, advertise capabilities, and execute bounded jobs. Registration is not proof of remote inference; test a real job round-trip.
6. **Operations** — Health, provider, memory, worker, and model-mode diagnostics. Production fails closed for secrets, CORS, and authentication. Development mock mode must be clearly labeled and rejected in production.

## Delivery milestones

### A — Reconcile and secure the source
- Synchronize the latest locally tested implementation with this repository.
- Preserve the current working branch and review the diff before merging.
- Keep CORS restricted and external errors sanitized.
- Ensure secrets are read only from environment/secret storage and never committed.
- Acceptance: clean install, startup, focused tests, and Docker smoke test from the exact Git commit.

### B — Real-model end-to-end path
- Configure one real provider first; keep the provider interface extensible.
- Test normal chat, streaming, timeout, rate limit, and provider-failure fallback.
- Surface whether output came from the own model, a hosted provider, or a mock.
- Acceptance: a real prompt returns a genuine model response with provider/model diagnostics and no mock marker.

### C — Persistent, user-controlled memory
- Test ingest -> retrieve -> restart -> retrieve.
- Make fallback mode explicit; never imply dictionary memory is persistent.
- Add inspect/export/delete controls and privacy boundaries.
- Acceptance: persistence survives container restart on the configured volume; cloud sync remains opt-in.

### D — Safe agent actions
- Exercise one read-only tool, one reversible write, and one external action.
- Require approval for consequential actions and enforce workspace/path boundaries.
- Acceptance: tool trace is inspectable; denied actions do not execute; failures are recoverable.

### E — Real device/worker round-trip
- Register a local or remote worker, submit a bounded inference job, receive its result, and handle timeout/disconnect.
- Acceptance: successful job execution, not merely registration/heartbeat.

## Constraints

- Prefer free/no-card services where viable, but do not hard-code assumptions about changing free-tier quotas or model availability.
- Keep local operation useful without a GPU; use hosted inference when available.
- Do not add architecture layers without a measured requirement.
- Do not expand a milestone after its acceptance criteria pass.