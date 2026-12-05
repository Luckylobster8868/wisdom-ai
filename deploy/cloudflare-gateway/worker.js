/**
 * WISDOM free-tier gateway — ONE OpenAI-compatible endpoint, ONE key, many free providers.
 * Runs on Cloudflare Workers (free plan, no server, never "sleeps").
 *
 *   POST /v1/chat/completions   model: "fast" | "smart" (or "auto")
 *   GET  /health                which providers have a key configured (no secrets)
 *
 * Auth: Authorization: Bearer <GATEWAY_KEY>   (Worker secret)
 * Providers are tried in order; a provider is skipped when it has no key, and put on a short
 * cooldown after 429/5xx/network errors. Streaming responses are passed straight through.
 *
 * PRIVACY: this is a CLOUD path. WISDOM only sends to it with consent, with private memory removed and
 * secrets redacted. Free tiers may train on prompts (Gemini free, Mistral free) — never route anything
 * you wouldn't paste into a public chatbot.
 */

// Model names change often. Verify them in each provider's console and override with the MODEL_MAP secret
// (JSON: {"groq":{"smart":"...","fast":"..."}, ...}) instead of editing this file.
const PROVIDERS = [
  { id: "groq",       key: "GROQ_API_KEY",       url: "https://api.groq.com/openai/v1/chat/completions",
    models: { smart: "openai/gpt-oss-120b", fast: "llama-3.1-8b-instant" } },
  { id: "cerebras",   key: "CEREBRAS_API_KEY",   url: "https://api.cerebras.ai/v1/chat/completions",
    models: { smart: "gpt-oss-120b", fast: "gpt-oss-120b" } },
  { id: "gemini",     key: "GEMINI_API_KEY",     url: "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
    models: { smart: "gemini-flash-latest", fast: "gemini-flash-latest" } },
  { id: "openrouter", key: "OPENROUTER_API_KEY", url: "https://openrouter.ai/api/v1/chat/completions",
    models: { smart: "openrouter/free", fast: "openrouter/free" } },
  { id: "mistral",    key: "MISTRAL_API_KEY",    url: "https://api.mistral.ai/v1/chat/completions",
    models: { smart: "mistral-small-latest", fast: "mistral-small-latest" } },
];

const COOLDOWN_MS = 45_000;
const cooldown = new Map(); // per-isolate, best effort

const json = (obj, status = 200, extra = {}) =>
  new Response(JSON.stringify(obj), { status, headers: { "content-type": "application/json", ...extra } });

function safeEqual(a, b) {
  if (typeof a !== "string" || typeof b !== "string" || a.length !== b.length) return false;
  let r = 0;
  for (let i = 0; i < a.length; i++) r |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return r === 0;
}

function providerList(env) {
  let override = {};
  try { override = env.MODEL_MAP ? JSON.parse(env.MODEL_MAP) : {}; } catch (_) { /* ignore bad JSON */ }
  const order = (env.PROVIDER_ORDER || "").split(",").map((s) => s.trim()).filter(Boolean);
  let list = PROVIDERS.map((p) => ({ ...p, models: { ...p.models, ...(override[p.id] || {}) } }));
  if (order.length) {
    list = order.map((id) => list.find((p) => p.id === id)).filter(Boolean)
      .concat(list.filter((p) => !order.includes(p.id)));
  }
  return list.filter((p) => env[p.key]);
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (url.pathname === "/health") {
      return json({ ok: true, providers: providerList(env).map((p) => p.id) });
    }
    if (url.pathname !== "/v1/chat/completions" || request.method !== "POST") {
      return json({ error: "not_found" }, 404);
    }
    if (!env.GATEWAY_KEY || env.GATEWAY_KEY.length < 16) {
      return json({ error: "gateway_not_configured" }, 503);
    }
    const auth = request.headers.get("authorization") || "";
    if (!safeEqual(auth, `Bearer ${env.GATEWAY_KEY}`)) {
      return json({ error: "unauthorized" }, 401, { "www-authenticate": "Bearer" });
    }

    let body;
    try { body = await request.json(); } catch (_) { return json({ error: "bad_json" }, 400); }
    if (!Array.isArray(body.messages) || body.messages.length === 0) {
      return json({ error: "messages_required" }, 400);
    }
    const tier = body.model === "fast" ? "fast" : "smart";
    const providers = providerList(env);
    if (providers.length === 0) return json({ error: "no_provider_keys_configured" }, 503);

    const now = Date.now();
    const ready = providers.filter((p) => (cooldown.get(p.id) || 0) <= now);
    const ordered = ready.length ? ready : providers; // everything cooling down: try anyway
    const tried = [];

    for (const p of ordered) {
      try {
        const upstream = await fetch(p.url, {
          method: "POST",
          headers: { "content-type": "application/json", authorization: `Bearer ${env[p.key]}` },
          body: JSON.stringify({ ...body, model: p.models[tier] }),
        });
        if (upstream.status === 429 || upstream.status >= 500) {
          cooldown.set(p.id, Date.now() + COOLDOWN_MS);
          tried.push(`${p.id}:${upstream.status}`);
          continue;
        }
        if (upstream.status === 401 || upstream.status === 403 || upstream.status === 404) {
          cooldown.set(p.id, Date.now() + 10 * COOLDOWN_MS); // bad key / retired model: back off longer
          tried.push(`${p.id}:${upstream.status}`);
          continue;
        }
        const headers = new Headers(upstream.headers);
        headers.set("x-wisdom-provider", p.id);
        headers.set("x-wisdom-model", p.models[tier]);
        return new Response(upstream.body, { status: upstream.status, headers });
      } catch (_) {
        cooldown.set(p.id, Date.now() + COOLDOWN_MS);
        tried.push(`${p.id}:network`);
      }
    }
    return json({ error: "all_providers_failed", tried }, 503);
  },
};
