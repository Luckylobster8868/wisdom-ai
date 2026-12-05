# WISDOM Roadmap

WISDOM is a **private, local-first personal AI**: it listens (when permitted), understands, remembers,
plans, acts, verifies, and learns — without a third-party cloud owning your memory.

Loop: **Perceive → Understand → Evaluate → Decide → Execute → Verify → Learn**.

## Non-negotiables

| Requirement | Meaning |
|---|---|
| Privacy | Personal memory, files and traces stay local; cloud inference only with explicit consent |
| Availability | 24/7 *service*, honest about 24/7 *execution* (an off laptop can't run local tools) |
| Intelligence | Right model for the task; small local model first, bigger model when allowed |
| Execution | Real file / app / workflow actions, verified — not just text |
| Memory | Persistent, searchable, deletable |
| Efficiency | Few tokens, low latency, low RAM/CPU |
| Honesty | Nothing is "done" until it has been tested; metrics over vibes |

NRA-X stays isolated and shadow-only until measured evidence justifies more.

## Status (verified = executed in a test or smoke run)

| Area | State |
|---|---|
| Auth, SSRF, node registry, NRA-X shadow | Verified (existing suite) |
| Privacy gateway (consent policy, private-context withholding, redaction, training scrub) | **Verified** — `tests/test_privacy_gateway.py` + HTTP smoke test |
| Self-hosted model routing (Ollama / llama.cpp, task-aware fast/smart, fail-over) | **Verified** against a fake OpenAI-compatible server; **not yet against a real model on real hardware** |
| Free 24/7 model hosting (Oracle/Tailscale) | Script written, **unverified on a live VM** |
| Real-model quality / latency on the Dell | Not measured yet → run `scripts/bench_local_llm.py` |
| Render deploy, Supabase RLS, remote GPU workers | Unverified |

### Known privacy leaks (tracked by `tests/test_no_direct_provider_calls.py`)

`wisdom_agent.py`, `vision_module.py`, `task_verifier.py`, `command_learner.py`, `startup_greeting.py`,
`backend/multimodal/processor.py` call cloud providers directly and bypass the gateway.
`/transcribe` (voice → Groq Whisper) is now gated by the consent policy but still cloud-only.

## Milestones

| P | Milestone | Done when |
|---|---|---|
| P0 | Route every LLM call through `AIRouter` | Allowlist in `test_no_direct_provider_calls.py` is empty |
| P0 | Real local model on the Dell | `bench_local_llm.py` ≥ 8 tok/s on the fast model; chat works with no cloud key |
| P0 | One reproducible codebase | GitHub `main` == local tested tree; CI runs the suite |
| P1 | Persistent local memory with delete | Survives restart; "forget X" removes it from Chroma + KB |
| P1 | Agent execution + verification | Multi-step task → verified result → honest report; retries are safe |
| P1 | Background task manager | Queue, resume after crash, notifications |
| P2 | Local speech-to-text (faster-whisper) | `/transcribe` works with cloud off |
| P2 | Wake-word with explicit mic control | Visible indicator, one-click off |
| P2 | Always-on relay | Encrypted task delivery, honest uptime reporting |
| P3 | Learning from local traces | Routing improves on measured outcomes |
| P3 | Benchmarks | Task completion, false-execution rate, latency, tokens/task, RAM, privacy-leak tests |

## Definition of done

> "Find duplicates in my project folder, clean them up, update the docs, tell me what changed."
> WISDOM inspects, plans, executes, verifies, reports what changed and what failed, remembers the outcome
> locally — in the background, with permissions, on hardware you own.
