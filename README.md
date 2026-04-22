# 🧠 SENTIENT AI v2 — True Textbook AI

Not just another LLM wrapper.

## What Makes v2 Different

| Component | v1 | v2 |
|---|---|---|
| Knowledge Base | ❌ | ✅ Facts as semantic triples |
| Reasoning Engine | ❌ | ✅ Forward + backward chaining |
| Belief System | ❌ | ✅ Confidence tracking |
| Learning speed | Every 5000 examples | ✅ Every single interaction |
| Logic source | LLM guess | ✅ Pure Python rules |

## Architecture

```
User Message
    ↓
[L1] Input Guard (security)
    ↓
[L5] Domain Detection (auto-classify)
    ↓
[NEW] Knowledge Base Query (what do we know?)
    ↓
[NEW] Reasoning Engine (forward chain → derive new facts)
    ↓
[NEW] Belief Check (confidence — what are we sure about?)
    ↓
[L3] World Model Planner (goal + constraints)
    ↓
[L6] Episodic Memory Retrieval
    ↓
[L2] LLM Generation (language only — context has KB + reasoning)
    ↓
[L4] Symbolic Verifier (30+ formal rules)
    ↓
[OUT] Output Guard
    ↓
[NEW] Real-time Learning (extract facts → update KB IMMEDIATELY)
    ↓
Response to User
```

## Quick Start

```bash
git clone https://github.com/your-username/sentient-ai-v2
cd sentient-ai-v2
pip install -r requirements.txt
cp .env.example .env
# Edit .env → add GROQ_API_KEY
uvicorn backend.main:app --reload --port 8000
# Open: http://localhost:8000/docs
```

## New API Endpoints (v2)

```
GET  /health          → includes kb_facts count
GET  /admin/kb/search?topic=Python&secret=...  → search KB directly
POST /ingest          → ingests into both episodic memory AND knowledge base
```

## How Real-time Learning Works

Every message you send:
1. AI extracts facts: `(Python, is_a, interpreted_language)`
2. Stores in Knowledge Base (persists to disk)
3. Reasoning engine derives: `(Python, is_generally, slower_than_compiled)`
4. Next conversation — AI already knows this

No training run needed. Happens in ~10-50ms per interaction.

## Total Cost: ₹0
