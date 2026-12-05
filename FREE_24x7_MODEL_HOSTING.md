# Free, private, always-on model for WISDOM — step by step

**Goal:** WISDOM answers with a real model you control, 24/7, at ₹0, without a pile of API keys,
and without private memory ever leaving your devices.

## The honest picture (read this first)

- **There is no free 24/7 GPU anywhere.** Free GPU offers (Kaggle, Colab, HF ZeroGPU) are time-limited.
  A *free, always-on* model means a **small model on a CPU**. That is good for routing, summaries,
  planning, tool-calling and everyday chat. It is **not** frontier-level reasoning.
- So the design is a **ladder**, which the router now implements:
  1. **Your own model** (laptop → always-on VM) — first choice, private, free.
  2. **Your own remote workers** (Kaggle/Lightning nodes, HF Space) — no private memory is sent.
  3. **Free-tier gateway** (Step 0): one endpoint + one key in front of Groq / Cerebras / Gemini / OpenRouter —
     *only* when you switch "Cloud models" ON (or the request sends `X-Wisdom-Cloud-Consent: allow`);
     prompts are redacted and private memory is removed.
- WISDOM holds **one** cloud key (the gateway's). The provider keys live in the gateway, not in WISDOM.

Things I can't do for you: create accounts, enter a card/phone number, click through the Oracle console,
or run commands on your laptop. Everything below is a paste-and-run step for you.

---

## Step 0 — The jugaad: one free, always-on endpoint in front of many free big models (30 min)

Free tiers are large now (as of Nov 2026, per published lists — they change, re-check): Groq ~1,000 requests/day on
a 120B model, Cerebras ~1M tokens/day, Gemini free tier, OpenRouter `:free` models (only 50 requests/day), plus
Cloudflare/NVIDIA/Mistral. One provider runs out → the next takes over. A **Cloudflare Worker** (free plan, no server,
doesn't sleep) pools them behind one OpenAI-compatible URL. WISDOM sees one URL and one key.

```bash
cd deploy/cloudflare-gateway
node test_worker.mjs                       # 1. offline self-test (mock providers) — must print "all passed"
npm i -g wrangler && wrangler login        # 2. free Cloudflare account, browser login
wrangler deploy                            # 3. prints https://wisdom-gateway.<you>.workers.dev
KEY=$(openssl rand -hex 24); echo $KEY     # 4. your gateway password — save it
wrangler secret put GATEWAY_KEY            #    paste $KEY
wrangler secret put GROQ_API_KEY           #    each takes ~2 min to create, no card (per provider pages)
wrangler secret put CEREBRAS_API_KEY       #    add at least two so fail-over has somewhere to go
wrangler secret put GEMINI_API_KEY         #    (skip any you don't want; unset providers are ignored)
curl https://wisdom-gateway.<you>.workers.dev/health     # lists providers that have a key
curl https://wisdom-gateway.<you>.workers.dev/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -H "content-type: application/json" -d '{"model":"fast","messages":[{"role":"user","content":"say ok"}]}'
```

Then in WISDOM's `.env` and restart:

```bash
CLOUD_GATEWAY_URL=https://wisdom-gateway.<you>.workers.dev/v1
CLOUD_GATEWAY_KEY=<the KEY from step 4>
```

Click the **Cloud models** switch in the UI (or send `X-Wisdom-Cloud-Consent: allow`). Routing order is:
your own model first (private), then the gateway (cloud).

Honest caveats:
- **Privacy:** it's a cloud path. Some free tiers may train on prompts (Gemini free; Mistral's free plan requires
  opting in). WISDOM sends it only redacted prompts without private memory, and only with consent.
- **Model names rot.** If a provider retires a model the Worker skips it (401/403/404 → 7.5-minute back-off). Fix without
  redeploying code: `wrangler secret put MODEL_MAP` with `{"groq":{"smart":"<new id>"}}`; `PROVIDER_ORDER` sets priority.
- **Terms of service:** a personal gateway for your own use is the intended case; don't share the URL or resell access.
- The Worker is tested offline with mocked providers; **I have not run it against the real providers**.

### Alternative "own hardware" jugaad: an old Android phone (no card needed)

Termux + `llama.cpp` turns a spare phone into an always-on box. Reported results: a 6 GB phone fits 1–3B models, an
8 GB phone 3–4B; about 5–6 tokens/s on a mid-range phone; heat throttling and keeping it plugged in are the catch.
WISDOM's node registry already has a Termux node type. It's a good always-on "fast model", not a smart one.

## Step 1 — Run a model on your laptop (30 min, ₹0, fully private)

Your Dell has 24 GB RAM and no NVIDIA GPU → CPU inference. Use small, quantized models.

**Option 1 (recommended, you already use WSL2): install inside WSL2**

```bash
# in WSL2 Ubuntu
curl -fsSL https://ollama.com/install.sh | sh
(ollama serve >/tmp/ollama.log 2>&1 &)        # skip if systemd already started it
export OLLAMA_KEEP_ALIVE=-1                    # keep the model in RAM (no cold starts)
ollama pull qwen3:4b                           # fast model  (~2.5 GB)
ollama pull qwen3:8b                           # smarter model (~5 GB)
```

WSL2 only gets half your RAM by default. In Windows, create/edit `%UserProfile%\.wslconfig`:

```ini
[wsl2]
memory=16GB
```
then `wsl --shutdown` and reopen.

**Option 2: Windows-native Ollama** (installer from ollama.com/download), then run WISDOM in Docker with
`SELF_HOSTED_LLM_URLS=http://host.docker.internal:11434/v1`.

**Measure, don't guess** (this decides which model you keep):

```bash
python scripts/bench_local_llm.py --url http://127.0.0.1:11434/v1 --model qwen3:4b
python scripts/bench_local_llm.py --url http://127.0.0.1:11434/v1 --model qwen3:8b
```
Under ~5 tok/s feels broken, 8–15 is fine for chat, 20+ is snappy. Newer small models may beat
Qwen3 by the time you read this — swap the tag and re-measure.

**Point WISDOM at it** — add to `.env`:

```bash
CLOUD_INFERENCE_POLICY=consent
CLOUD_CONSENT_DEFAULT=false
SELF_HOSTED_LLM_URLS=http://127.0.0.1:11434/v1
SELF_HOSTED_LLM_FAST=qwen3:4b      # planning / quick answers
SELF_HOSTED_LLM_SMART=qwen3:8b     # reasoning / coding / agents
```
Restart WISDOM. Check `GET /providers` (needs your API key): `self_hosted.endpoints[0].reachable` must be `true`.
Chat now works with **zero cloud keys**.

## Step 2 — Reach it from your phone / other devices, privately (Tailscale, free)

1. Create a free account at tailscale.com; install the app on the laptop and phone; log in to the same account.
2. Make Ollama listen on the **tailnet address only** (not on every network). On Windows-native Ollama:
   in PowerShell run `tailscale ip -4` (e.g. `100.101.102.103`), then
   `setx OLLAMA_HOST "100.101.102.103:11434"` and restart Ollama. (Inside WSL2 the tailnet address isn't
   visible, so for remote access prefer Windows-native Ollama or the VM in Step 3.)
3. Add that address as an extra endpoint in `.env`, comma-separated:
   `SELF_HOSTED_LLM_URLS=http://127.0.0.1:11434/v1,http://100.101.102.103:11434/v1`.
   WISDOM probes each endpoint (1.5 s) and skips dead ones, so a powered-off machine fails over instantly.

Why Tailscale and not a public tunnel: it is end-to-end encrypted between *your* devices. A public tunnel
provider can read your prompts; WISDOM therefore refuses to send private memory to any public hostname
(it is treated as "owned remote" → sanitized prompts only, and it must be https + `SELF_HOSTED_LLM_KEY`).

## Step 3 — Make it truly 24/7: an always-free VM (optional, needs a card for verification)

Laptop off ⇒ model off. For 24/7, put a small model on an always-free cloud VM.

> ⚠️ **Oracle changed the deal in 2026.** The famous "4 OCPU / 24 GB free forever" Ampere A1 allowance was
> cut to **2 OCPU / 12 GB** (from mid-2026), and people reported instances being disabled after the
> free trial ended or when over the new limit. Check what the console labels *Always Free-eligible*
> when you create the VM, never exceed it, and expect to retry if "out of capacity".

1. Sign up at cloud.oracle.com (card verification required; pick your home region carefully — it can't change).
2. Compute → Create instance → Image: **Ubuntu 24.04 (aarch64)** → Shape: **VM.Standard.A1.Flex**, sized within
   the *Always Free-eligible* limit shown. Add your SSH key. Keep the default security list (only SSH open).
3. SSH in, then:
   ```bash
   git clone https://github.com/Luckylobster8868/wisdom-ai && cd wisdom-ai
   FAST_MODEL=qwen3:4b bash deploy/oracle/setup.sh      # add SMART_MODEL=qwen3:8b if RAM allows
   ```
   The script installs Tailscale + Ollama, binds Ollama to the **tailnet IP only**, keeps the model
   resident in RAM, adds swap, and prints the exact `.env` lines to use. It is **untested on a live VM** —
   I had no Oracle/Tailscale access — so run the verify commands it prints.
4. On the laptop: `python scripts/bench_local_llm.py --url http://<tailnet-ip>:11434/v1 --model qwen3:4b`
5. Add `http://<tailnet-ip>:11434/v1` to `SELF_HOSTED_LLM_URLS` after the laptop endpoint.

Idle-VM reclamation: Oracle may reclaim Always Free instances that sit idle. A resident model that really
serves requests is the legitimate way to stay active; don't add fake CPU burners — and read Oracle's current "Reclamation of Idle Compute Instances" rule yourself.

## Things that do NOT work (so you don't lose a weekend)

- **Hugging Face Docker/CPU Spaces:** per HF's current docs, *creating* Docker/Gradio Spaces that run on
  compute needs a paid plan; free accounts keep up to 2 **ZeroGPU Gradio** Spaces (your existing
  `HF_SPACE_URL` own-model path) with a small daily GPU quota — fine as a backup, not an always-on server.
- **Render free web service:** sleeps when idle and has no GPU; fine for the WISDOM *controller*, not for a model.
- **Kimi K3 / other giant models self-hosted:** need multi-GPU servers. Use them only as an optional cloud
  provider behind the consent switch.

## How "good decisions" work now

- `planning` / quick tasks → `SELF_HOSTED_LLM_FAST`; `reasoning` / `coding` / `agent` → `SELF_HOSTED_LLM_SMART`.
- Unreachable endpoint → skipped in ≤1.5 s, next endpoint, then (only if allowed) cloud.
- Qwen3 "thinking" tokens are switched off for self-hosted Qwen3 (they make CPU inference crawl).
  Set `SELF_HOSTED_LLM_NO_THINK=false` to allow them for hard problems.
- Answers produced with private context are **not** saved as training data (`TRAIN_ON_PRIVATE=false`).

## Privacy you can verify

- `GET /providers` → `privacy.totals` counts what went where (external / owned / private-ok), how many
  private blocks were withheld, how many secrets were redacted. It stores metadata only, never prompts.
- `pytest tests/test_privacy_gateway.py` proves: private memory reaches only your own machine; cloud is
  blocked without consent; `local_only` can't be overridden; training data is scrubbed.
- `pytest tests/test_no_direct_provider_calls.py` fails if new code talks to a cloud LLM outside the router.
  Known remaining leaks are listed in that file (notably `wisdom_agent.py`) — see `WISDOM_ROADMAP.md`.
