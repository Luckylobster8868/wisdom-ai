"""
WISDOM Streaming Chat Router
==============================
Adds a true Server-Sent Events streaming endpoint at POST /chat/stream.

The existing /chat endpoint waits for the FULL response before returning
(sometimes 8-15 seconds for deep/long answers). This feels slow and dead.

This router streams tokens as they arrive — the user sees the response
being written word by word, like ChatGPT/Claude.

HOW IT WORKS:
  1. Client POSTs to /chat/stream with same ChatRequest body as /chat
  2. Server immediately starts streaming SSE events:
     - {"type":"thinking","step":{"title":...,"content":...}} for thinking steps
     - {"type":"token","text":"..."} for response tokens (chunked by sentence)
     - {"type":"sources","sources":[...]} when web search completes
     - {"type":"done","meta":{...}} when complete (latency, provider, etc.)
     - {"type":"error","message":"..."} on failure
  3. Deep mode streams thinking steps LIVE as each phase completes,
     then streams the final answer token by token.

FRONTEND USAGE (fetch + ReadableStream):
  const resp = await fetch('/chat/stream', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({ message: 'explain quantum computing', deep_mode: true })
  });
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    const lines = decoder.decode(value).split('\\n');
    for (const line of lines) {
      if (line.startsWith('data: ')) {
        const event = JSON.parse(line.slice(6));
        if (event.type === 'token') appendText(event.text);
        if (event.type === 'thinking') showThinkingStep(event.step);
        if (event.type === 'done') finalise(event.meta);
      }
    }
  }

PROVIDER STREAMING:
  Groq and OpenRouter both support streaming (stream=True). This router
  uses them when available. Gemini uses chunked simulation (sentence-by-sentence)
  since the free Gemini REST API doesn't support SSE natively.
"""
from __future__ import annotations

import os
import json
import time
import asyncio
import httpx
from typing import AsyncGenerator

from fastapi import APIRouter, Header, Request
from fastapi.responses import StreamingResponse

from backend.models.schemas import ChatRequest
from monitoring.logger import get_logger
from backend.routers.device_control import require_device_control

logger = get_logger("wisdom.stream")
router = APIRouter()


# ── SSE helper ────────────────────────────────────────────────────────────────

def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


async def _with_heartbeat(agen, timeout: float = 5.0):
    """
    Wraps an async token generator so a stall before the first (or any)
    chunk doesn't leave the SSE stream completely silent. Yields
    ("data", token) for real chunks or ("heartbeat", None) if nothing
    arrived within `timeout` seconds — caller turns heartbeats into a
    lightweight status event so the UI never looks frozen while a
    provider call is still legitimately in flight (confirmed cause of
    the "spins for a few seconds then appears stopped" symptom: no
    progress event existed at all on this path before a token — or a
    full failure — arrived).
    """
    it = agen.__aiter__()
    while True:
        try:
            item = await asyncio.wait_for(it.__anext__(), timeout=timeout)
            yield ("data", item)
        except asyncio.TimeoutError:
            yield ("heartbeat", None)
        except StopAsyncIteration:
            return


# ── Groq streaming ────────────────────────────────────────────────────────────

async def _stream_groq(prompt: str, system: str, max_tokens: int) -> AsyncGenerator[str, None]:
    """Stream from Groq using OpenAI-compatible SSE."""
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        return

    payload = {
        "model":       "llama-3.3-70b-versatile",
        "messages":    [
            {"role": "system",  "content": system},
            {"role": "user",    "content": prompt},
        ],
        "max_tokens":  max_tokens,
        "temperature": 0.65,
        "stream":      True,
    }

    async with httpx.AsyncClient(timeout=60) as client:
        async with client.stream(
            "POST",
            "https://api.groq.com/openai/v1/chat/completions",
            json=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type":  "application/json",
            },
        ) as resp:
            if resp.status_code != 200:
                return
            async for line in resp.aiter_lines():
                if line.startswith("data: "):
                    chunk = line[6:]
                    if chunk.strip() == "[DONE]":
                        return
                    try:
                        data   = json.loads(chunk)
                        delta  = data["choices"][0].get("delta", {})
                        token  = delta.get("content", "")
                        if token:
                            yield token
                    except Exception:
                        continue


# ── OpenRouter streaming ──────────────────────────────────────────────────────

async def _stream_openrouter(prompt: str, system: str, max_tokens: int) -> AsyncGenerator[str, None]:
    """Stream from OpenRouter (fallback if Groq unavailable)."""
    api_key = os.getenv("OPENROUTER_API_KEY", "")
    if not api_key:
        return

    payload = {
        "model":      "meta-llama/llama-3.3-70b-instruct",
        "messages":   [
            {"role": "system", "content": system},
            {"role": "user",   "content": prompt},
        ],
        "max_tokens":  max_tokens,
        "temperature": 0.65,
        "stream":      True,
    }

    async with httpx.AsyncClient(timeout=60) as client:
        async with client.stream(
            "POST",
            "https://openrouter.ai/api/v1/chat/completions",
            json=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type":  "application/json",
                "HTTP-Referer":  "https://wisdom-ai.app",
            },
        ) as resp:
            if resp.status_code != 200:
                return
            async for line in resp.aiter_lines():
                if line.startswith("data: "):
                    chunk = line[6:]
                    if chunk.strip() == "[DONE]":
                        return
                    try:
                        data  = json.loads(chunk)
                        token = data["choices"][0].get("delta", {}).get("content", "")
                        if token:
                            yield token
                    except Exception:
                        continue


# ── Sentence chunker (for non-streaming providers) ────────────────────────────

async def _simulate_stream(text: str, chunk_size: int = 6) -> AsyncGenerator[str, None]:
    """
    Chunk a completed response into word-groups for pseudo-streaming.
    Used for Gemini (no native SSE) and as the deep-mode final answer stream.
    """
    words = text.split()
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        if i > 0:
            chunk = " " + chunk
        yield chunk
        await asyncio.sleep(0.02)   # 20ms per chunk → natural reading speed


# ── Main streaming endpoint ───────────────────────────────────────────────────

@router.post("/chat/stream")
async def stream_chat(
    body: ChatRequest,
    request: Request,
    x_device_control_secret: str = Header(default="", alias="X-Device-Control-Secret"),
):
    """
    Streaming version of /chat. Returns SSE events.
    Supports all ChatRequest fields including deep_mode, agent_mode, images.
    """
    if body.agent_mode:
        require_device_control(request, x_device_control_secret)
    pipeline  = request.app.state.pipeline
    t_start   = time.time()

    async def event_stream() -> AsyncGenerator[str, None]:
        try:
            # ── Deep mode: run full pipeline, stream thinking steps live ──
            if body.deep_mode:
                yield _sse({"type": "status", "text": "🧠 Deep mode activated — starting analysis..."})

                # Run deep engine in a thread (it's sync)
                import functools
                from backend.cognition.deep_engine import DeepEngine

                engine = pipeline.deep_engine

                # We monkey-patch the engine's _synthesise to stream the final answer
                # All thinking steps are collected synchronously first
                loop = asyncio.get_event_loop()

                result = await loop.run_in_executor(
                    None,
                    functools.partial(
                        engine.run,
                        message   = body.message,
                        search_fn = _sync_web_search,
                        history   = body.history,
                        domain    = str(body.domain),
                    )
                )

                # Stream thinking steps
                for step in result.thinking_steps:
                    yield _sse({
                        "type": "thinking",
                        "step": {
                            "step_no":    step.step_no,
                            "title":      step.title,
                            "content":    step.content,
                            "elapsed_ms": step.elapsed_ms,
                            "quantum":    getattr(step, "quantum", False),
                        }
                    })
                    await asyncio.sleep(0.05)   # Slight gap so frontend can render

                # Stream sources
                if result.sources:
                    yield _sse({"type": "sources", "sources": result.sources})

                # Stream final answer word by word
                yield _sse({"type": "start_answer"})
                async for chunk in _simulate_stream(result.final_answer, chunk_size=8):
                    yield _sse({"type": "token", "text": chunk})

                # Done
                yield _sse({
                    "type":           "done",
                    "meta": {
                        "latency_ms":     int((time.time() - t_start) * 1000),
                        "deep_passes":    result.total_passes,
                        "quantum_used":   result.quantum_used,
                        "quantum_backend": result.quantum_backend,
                        "sources_count":  len(result.sources),
                    }
                })
                return

            # ── Code generation: run the real pipeline, stream REAL progress ──
            # Previously "standard mode" used a generic system prompt and had
            # no code-gen path at all — a code request here would either fall
            # through to a plain chat answer or need the blocking /chat
            # endpoint. This runs the actual multi-pass pipeline
            # (_generate_and_verify_code — syntax checks, complexity pass,
            # reasoning/repetition guards, all of it) in a background thread,
            # and polls its real thinking_steps list every 300ms so the
            # frontend sees genuine progress ("Planning...", "Building
            # auth.py...", "Reviewing 4/12...") instead of a canned animation.
            try:
                intent = await asyncio.get_event_loop().run_in_executor(
                    None, pipeline._classify_intent, body.message
                )
            except Exception:
                intent = {"is_code": False, "code_scale": "none", "needs_search": False, "domain": "general"}

            if intent.get("is_code"):
                yield _sse({"type": "status", "text": "Planning your project..."})
                progress_list: list = []
                loop = asyncio.get_event_loop()
                code_future = loop.run_in_executor(
                    None,
                    lambda: pipeline._generate_and_verify_code(
                        body.message, None,
                        scale=intent.get("code_scale") if intent.get("code_scale") != "none" else "medium",
                        progress_list=progress_list,
                    ),
                )
                sent = 0
                last_progress_at = time.time()
                heartbeat_n = 0
                while not code_future.done():
                    if len(progress_list) > sent:
                        for s in progress_list[sent:]:
                            yield _sse({"type": "thinking", "step": s})
                        sent = len(progress_list)
                        last_progress_at = time.time()
                        heartbeat_n = 0
                    elif time.time() - last_progress_at > 6:
                        # No real progress for 6+ seconds — likely a slow
                        # provider fallback or a rate-limit retry sleeping
                        # silently (confirmed in production: single
                        # free-tier calls have taken up to 220s with zero
                        # progress_list updates during that whole window).
                        # Surface SOMETHING so the UI never looks frozen.
                        heartbeat_n += 1
                        msg = (
                            "Still working — the model provider is slower than usual..."
                            if heartbeat_n == 1 else
                            "Still working — this is taking longer than expected, hang tight..."
                        )
                        yield _sse({"type": "thinking", "step": {"step": msg, "status": "active"}})
                        last_progress_at = time.time()
                    await asyncio.sleep(0.3)
                # Flush any final steps appended right as it finished
                if len(progress_list) > sent:
                    for s in progress_list[sent:]:
                        yield _sse({"type": "thinking", "step": s})

                code_result = code_future.result()
                files = code_result.get("files", []) if isinstance(code_result, dict) else []

                # ── Summary text before the file cards ──────────────────────
                # Previously this branch jumped straight from "thinking" events
                # to the "files" event with zero narrative — the user saw a
                # pile of file cards with no explanation of what was built.
                # Emit a short human-readable summary as a token event first,
                # using the metadata _generate_and_verify_code already returns
                # (project_name, file_count, total_lines, bugs_fixed).
                # ── 'simple' scale: no file cards, the whole answer (code +
                # explanation) lives in raw_response instead. Previously this
                # branch only fired when `files` was non-empty, so a simple-
                # scale response — thinking steps done, files always [] —
                # never got its actual content streamed to the client at all.
                if isinstance(code_result, dict) and not files and code_result.get("raw_response"):
                    async for chunk in _simulate_stream(code_result["raw_response"], chunk_size=8):
                        yield _sse({"type": "token", "text": chunk})
                    yield _sse({
                        "type": "done",
                        "meta": {
                            "latency_ms": int((time.time() - t_start) * 1000),
                            "file_count": 0,
                        }
                    })
                    return

                if isinstance(code_result, dict) and files:
                    project_name = code_result.get("project_name") or "your project"
                    file_count   = code_result.get("file_count", len(files))
                    total_lines  = code_result.get("total_lines", 0)
                    bugs_fixed   = code_result.get("bugs_fixed", 0)
                    description  = (code_result.get("description") or "").strip()
                    arch_summary = (code_result.get("architecture_summary") or "").strip()

                    summary_lines = []
                    if description:
                        summary_lines.append(f"**{project_name}** — {description}")
                    else:
                        # Fallback for any code path that doesn't supply a
                        # description (shouldn't happen now that both medium
                        # and large scale populate it, but keeps this branch
                        # safe if a new scale is added later without one).
                        summary_lines.append(f"Here's **{project_name}** — {file_count} files, {total_lines:,} lines total.")
                    if arch_summary:
                        summary_lines.append(arch_summary)
                    summary_lines.append(f"{file_count} files, {total_lines:,} lines total.")
                    if bugs_fixed:
                        summary_lines.append(f"Caught and fixed {bugs_fixed} issue(s) during review.")

                    # Group files by top-level folder for a quick structure overview
                    top_dirs: dict = {}
                    for f in files:
                        name = f.get("name", "")
                        top = name.split("/")[0] if "/" in name else "(root)"
                        top_dirs.setdefault(top, 0)
                        top_dirs[top] += 1
                    if len(top_dirs) > 1:
                        parts = ", ".join(f"`{d}/` ({n})" if d != "(root)" else f"{n} root file(s)"
                                          for d, n in top_dirs.items())
                        summary_lines.append(f"Structure: {parts}.")

                    summary_text = " ".join(summary_lines) + "\n\n"
                    yield _sse({"type": "token", "text": summary_text})

                yield _sse({"type": "files", "files": [
                    {"name": f.get("name"), "language": f.get("language"), "content": f.get("content")}
                    for f in files
                ]})
                yield _sse({
                    "type": "done",
                    "meta": {
                        "latency_ms": int((time.time() - t_start) * 1000),
                        "file_count": len(files),
                    }
                })
                return

            # ── Standard chat: real intent-classified, humanized system prompt ──
            yield _sse({"type": "status", "text": "Thinking..."})

            # Build a real system prompt reflecting the actual classified
            # domain and the same quality-bar rules the blocking /chat
            # endpoint uses — previously this was one generic, thin system
            # message regardless of what was actually being asked.
            enriched = body.message
            system   = (
                "You are WISDOM AI — a sharp, well-read assistant, not a template. "
                "Be direct, precise, and genuinely helpful. Match the user's tone and "
                "expertise level. Use markdown formatting where it genuinely helps "
                "(not by default). "
                "\n\nQUALITY BAR: State each fact once — never repeat the same point in "
                "prose, then a table, then a closing paragraph. Only use a table when "
                "content is genuinely tabular. Match tone to content — serious topics get "
                "measured language, light topics can be warmer. Don't manufacture a "
                "closing sentence just to have one — stop when the answer is complete."
            )

            # Inject session memory personalisation
            try:
                mem   = pipeline.session_store.load(body.user_id) if hasattr(pipeline, "session_store") else None
                if mem:
                    from backend.utils.session_memory import SessionMemoryStore
                    block = SessionMemoryStore().build_prompt_block(mem)
                    if block:
                        system = block + "\n\n" + system
            except Exception:
                pass

            # Try Groq streaming first, fall back to OpenRouter, then simulate
            streamed   = False
            full_text  = []
            hb_count   = 0

            async for kind, token in _with_heartbeat(_stream_groq(enriched, system, max_tokens=2048), timeout=5.0):
                if kind == "heartbeat":
                    hb_count += 1
                    yield _sse({"type": "status", "text":
                        "Still thinking..." if hb_count == 1 else
                        "Taking longer than usual — provider is slow right now..."})
                    continue
                yield _sse({"type": "token", "text": token})
                full_text.append(token)
                streamed = True

            if not streamed:
                hb_count = 0
                async for kind, token in _with_heartbeat(_stream_openrouter(enriched, system, max_tokens=2048), timeout=5.0):
                    if kind == "heartbeat":
                        hb_count += 1
                        yield _sse({"type": "status", "text":
                            "Still thinking..." if hb_count == 1 else
                            "Taking longer than usual — provider is slow right now..."})
                        continue
                    yield _sse({"type": "token", "text": token})
                    full_text.append(token)
                    streamed = True

            if not streamed:
                # Neither provider available — run normal pipeline and simulate stream
                result = await asyncio.get_event_loop().run_in_executor(
                    None, lambda: asyncio.run(pipeline.process(body))
                )
                async for chunk in _simulate_stream(result.response, chunk_size=8):
                    yield _sse({"type": "token", "text": chunk})
                    full_text.append(chunk)

            # Post-process: store in memory, learn
            full_response = "".join(full_text)
            try:
                pipeline.memory.store(
                    query    = body.message,
                    response = full_response,
                    metadata = {"domain": str(body.domain), "session_id": body.session_id},
                )
            except Exception:
                pass

            yield _sse({
                "type": "done",
                "meta": {
                    "latency_ms": int((time.time() - t_start) * 1000),
                    "streamed":   True,
                }
            })

        except Exception as e:
            logger.error(f"Stream error: {e}")
            yield _sse({"type": "error", "message": str(e)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":    "no-cache",
            "X-Accel-Buffering":"no",
            "Connection":       "keep-alive",
            "Access-Control-Allow-Origin": "*",
        },
    )


# ── Sync web search wrapper (for run_in_executor) ────────────────────────────

def _sync_web_search(query: str, num: int = 5) -> str:
    """Synchronous web search for use inside run_in_executor."""
    try:
        import httpx as _httpx
        key = os.getenv("SERPER_API_KEY", "")
        if not key:
            return ""
        r = _httpx.post(
            "https://google.serper.dev/search",
            json={"q": query, "num": num},
            headers={"X-API-KEY": key, "Content-Type": "application/json"},
            timeout=10,
        )
        r.raise_for_status()
        data    = r.json()
        results = data.get("organic", [])
        return "\n".join(
            f"{i+1}. {r.get('title','')} — {r.get('snippet','')} ({r.get('link','')})"
            for i, r in enumerate(results[:num])
        )
    except Exception:
        return ""
