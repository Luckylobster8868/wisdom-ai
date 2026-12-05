#!/usr/bin/env python3
"""Patch 01 - route startup_greeting.py through AIRouter + privacy gateway.

Run from the repo root:  python patch_01_startup_greeting.py
Idempotent. Anchor-based (no exact-string block matching). Verifies with py_compile.
"""
import py_compile
import re
import sys
from pathlib import Path

ROOT = Path.cwd()
SG = ROOT / "startup_greeting.py"
GUARD = ROOT / "tests" / "test_no_direct_provider_calls.py"
NEWTEST = ROOT / "tests" / "test_startup_greeting.py"

HELPERS = '''_FAILURE_MARKERS = ("\\U0001F512", "\\U0001F50C", "\\u26a0", "All configured providers")


def _priv(text: str) -> str:
    """Mark text private so the privacy gateway withholds it from cloud models."""
    try:
        from backend.privacy.gateway import private_block
        return private_block(text)
    except Exception:
        return ""  # gateway unavailable -> never send private text anywhere


def _router_available() -> bool:
    try:
        from backend.providers.router import get_router  # noqa: F401
        return True
    except Exception as e:
        logger.debug(f"AIRouter unavailable for briefing: {e}")
        return False


def _llm_briefing(prompt: str) -> Optional[str]:
    """One short generation via AIRouter (consent, redaction and self-hosted routing apply)."""
    try:
        from backend.providers.router import get_router
        text = (get_router().generate(prompt, task_type="fast", temperature=0.7,
                                      max_tokens=200, domain="general") or "").strip()
    except Exception as e:
        logger.debug(f"LLM briefing failed: {e}")
        return None
    if not text or text.startswith(_FAILURE_MARKERS):
        return None
    return text


'''

TEST = '''"""startup_greeting must use AIRouter + the privacy gateway, never a provider directly."""
from pathlib import Path

import pytest

import startup_greeting as sg

router_mod = pytest.importorskip("backend.providers.router")
gateway = pytest.importorskip("backend.privacy.gateway")


class FakeRouter:
    def __init__(self, reply=None, boom=False):
        self.reply, self.boom, self.prompts = reply, boom, []

    def generate(self, prompt, **kw):
        self.prompts.append(prompt)
        if self.boom:
            raise RuntimeError("router down")
        return self.reply


@pytest.fixture(autouse=True)
def stub_data(monkeypatch):
    monkeypatch.setattr(sg, "_get_task_summary",
                        lambda: {"completed": 2, "failed": 0, "recent": ["Deploy Render", "Fix auth"]})
    monkeypatch.setattr(sg, "_get_weather", lambda *a, **k: "30C clear")
    monkeypatch.setattr(sg, "_get_news", lambda: {"india": ["Headline A"]})


def _use(monkeypatch, router):
    monkeypatch.setattr(router_mod, "get_router", lambda: router)


def test_briefing_goes_through_router_with_tasks_marked_private(monkeypatch):
    fake = FakeRouter("Good day. Ready when you are, sir.")
    _use(monkeypatch, fake)
    assert sg.generate_briefing() == "Good day. Ready when you are, sir."
    assert len(fake.prompts) == 1
    assert gateway.PRIV_OPEN in fake.prompts[0]


@pytest.mark.parametrize("reply", [
    "\\U0001F512 Privacy policy (consent) blocked cloud models for this request",
    "\\U0001F50C Self-hosted model is configured but unreachable.",
    "\\u26a0\\ufe0f No AI provider API keys or active compute nodes are configured.",
    "All configured providers are currently rate-limited.",
    "",
])
def test_router_failure_text_is_never_spoken(monkeypatch, reply):
    _use(monkeypatch, FakeRouter(reply))
    out = sg.generate_briefing()
    assert "Wisdom AI is ready" in out
    assert "Privacy policy" not in out and "providers" not in out


def test_router_exception_falls_back(monkeypatch):
    _use(monkeypatch, FakeRouter(boom=True))
    assert "Wisdom AI is ready" in sg.generate_briefing()


def test_module_has_no_direct_provider_host():
    src = Path(sg.__file__).read_text(encoding="utf-8")
    assert "api.groq.com" not in src
'''


def die(msg):
    print("PATCH FAILED:", msg)
    sys.exit(1)


if not SG.exists():
    die("run this from the repo root (startup_greeting.py not found)")

src = SG.read_text(encoding="utf-8")
if "_llm_briefing" in src:
    print("startup_greeting.py already patched - skipping")
else:
    L = src.split("\n")

    def find(pred, start=0, what=""):
        for i in range(start, len(L)):
            if pred(L[i]):
                return i
        die("anchor not found: " + what)

    # 1. drop the unused module-level key
    k = find(lambda s: s.startswith("GROQ_KEY"), 0, "GROQ_KEY constant")
    del L[k]

    # 2. locate generate_briefing and insert helpers before it
    d = find(lambda s: s.startswith("def generate_briefing"), 0, "def generate_briefing")
    L[d:d] = HELPERS.rstrip("\n").split("\n") + ["", ""]
    d = find(lambda s: s.startswith("def generate_briefing"), 0, "def generate_briefing")

    # 3. condition: use router availability instead of a Groq key
    c = find(lambda s: s.strip() == "if not GROQ_KEY:", d, "if not GROQ_KEY")
    L[c] = L[c].replace("not GROQ_KEY", "not _router_available()")

    # 4. wrap task note as a private block
    t = find(lambda s: "- Tasks: {task_note" in s, d, "Tasks line in prompt")
    L[t] = L[t].replace("{task_note or", "{_priv(task_note) or")

    # 5. replace the direct httpx/Groq try-block
    p = find(lambda s: 'Generate the briefing now' in s, d, "end of prompt")
    a = find(lambda s: s == "    try:", p, "try: before httpx.post")
    b = find(lambda s: s.startswith("    # Fallback"), a, "# Fallback marker")
    L[a:b] = ["    text = _llm_briefing(prompt)", "    if text:", "        return text", ""]

    new = "\n".join(L)
    if "api.groq.com" in new:
        die("api.groq.com still present after patch")
    SG.write_text(new, encoding="utf-8")
    print("patched startup_greeting.py")

try:
    py_compile.compile(str(SG), doraise=True)
except py_compile.PyCompileError as e:
    die(f"startup_greeting.py does not compile: {e}")

# 6. shrink the guard allowlist
if GUARD.exists():
    g = GUARD.read_text(encoding="utf-8")
    g2 = re.sub(r',\s*"startup_greeting\.py"', "", g)
    if g2 != g:
        GUARD.write_text(g2, encoding="utf-8")
        print("removed startup_greeting.py from KNOWN_LEAKS")
    else:
        print("guard allowlist already clean")

# 7. add tests
if not NEWTEST.exists():
    NEWTEST.write_text(TEST, encoding="utf-8")
    print("created tests/test_startup_greeting.py")

print("OK - now run: python -m pytest tests/test_startup_greeting.py tests/test_no_direct_provider_calls.py -q")
