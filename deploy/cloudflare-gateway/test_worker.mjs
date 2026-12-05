// Run: node deploy/cloudflare-gateway/test_worker.mjs   (Node 18+, no dependencies)
import worker from "./worker.js";
import assert from "node:assert/strict";

const KEY = "k".repeat(24);
const env = { GATEWAY_KEY: KEY, GROQ_API_KEY: "g", CEREBRAS_API_KEY: "c", OPENROUTER_API_KEY: "o" };
const calls = [];
let script = {};
globalThis.fetch = async (url, init) => {
  const host = new URL(url).host;
  const body = JSON.parse(init.body);
  calls.push({ host, model: body.model, auth: init.headers.authorization });
  const r = script[host] ?? { status: 200 };
  if (r.throw) throw new Error("boom");
  return new Response(r.stream ?? JSON.stringify({ choices: [{ message: { content: `from ${host}` } }] }), { status: r.status });
};
const req = (body, key = KEY, path = "/v1/chat/completions") =>
  new Request("https://gw.test" + path, { method: "POST", headers: { authorization: `Bearer ${key}` }, body: JSON.stringify(body) });
const msg = { messages: [{ role: "user", content: "hi" }] };

// auth
assert.equal((await worker.fetch(req({ ...msg, model: "fast" }, "wrong"), env)).status, 401);
assert.equal((await worker.fetch(req({ ...msg }, KEY), { ...env, GATEWAY_KEY: "short" })).status, 503);
// happy path: model tier mapped per provider, first provider wins
let r = await worker.fetch(req({ ...msg, model: "fast" }), env);
assert.equal(r.status, 200); assert.equal(r.headers.get("x-wisdom-provider"), "groq");
assert.equal(calls.at(-1).model, "llama-3.1-8b-instant"); assert.equal(calls.at(-1).auth, "Bearer g");
// 429 on groq -> falls through to cerebras, groq goes on cooldown
calls.length = 0; script = { "api.groq.com": { status: 429 } };
r = await worker.fetch(req({ ...msg, model: "smart" }), env);
assert.equal(r.headers.get("x-wisdom-provider"), "cerebras");
calls.length = 0; r = await worker.fetch(req({ ...msg, model: "smart" }), env);
assert.equal(calls[0].host, "api.cerebras.ai", "cooled-down provider is skipped");
// network error + bad key cascade to openrouter
script = { "api.cerebras.ai": { throw: true }, "api.groq.com": { status: 401 } };
r = await worker.fetch(req({ ...msg, model: "smart" }), env);
assert.equal(r.headers.get("x-wisdom-provider"), "openrouter");
// everything failing -> 503 with a list (no secrets)
script = { "openrouter.ai": { status: 500 }, "api.cerebras.ai": { status: 500 }, "api.groq.com": { status: 500 } };
r = await worker.fetch(req({ ...msg }), env);
assert.equal(r.status, 503); assert.equal((await r.json()).error, "all_providers_failed");
// streaming passthrough
script = { "api.groq.com": { status: 200, stream: "data: {\"choices\":[{\"delta\":{\"content\":\"x\"}}]}\n\ndata: [DONE]\n\n" } };
const env2 = { GATEWAY_KEY: KEY, GROQ_API_KEY: "g" };
r = await worker.fetch(req({ ...msg, stream: true }), env2);
assert.ok((await r.text()).includes("[DONE]"));
// no provider keys / health / validation
assert.equal((await worker.fetch(req({ ...msg }), { GATEWAY_KEY: KEY })).status, 503);
assert.equal((await worker.fetch(req({ model: "fast" }), env)).status, 400);
const h = await (await worker.fetch(new Request("https://gw.test/health"), env)).json();
assert.deepEqual(h.providers, ["groq", "cerebras", "openrouter"]);
assert.ok(!JSON.stringify(h).includes("\"g\""));
// MODEL_MAP + PROVIDER_ORDER overrides
script = {}; calls.length = 0;
r = await worker.fetch(req({ ...msg, model: "smart" }), { ...env, PROVIDER_ORDER: "openrouter", MODEL_MAP: JSON.stringify({ openrouter: { smart: "my/model" } }) });
assert.equal(calls[0].host, "openrouter.ai"); assert.equal(calls[0].model, "my/model");
console.log("worker tests: all passed");
