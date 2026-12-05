"""Guard: no NEW code may talk to cloud LLM providers outside the router/privacy gateway.

The allowlist below is the known leak list from the privacy audit. Shrink it, never grow it:
route each file through AIRouter (or a local model) and delete its entry.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROVIDER_HOSTS = re.compile(
    r"api\.groq\.com|generativelanguage\.googleapis|openrouter\.ai|api\.together\.xyz|api\.cerebras\.ai")

KNOWN_LEAKS = {
    "backend/providers/router.py",       # the gateway itself (allowed)
    "backend/routers/transcribe.py",     # gated by privacy policy; local STT is P2
    "backend/multimodal/processor.py",
    "pipeline/fetch_data.py",            # public web data only
    "vision_module.py", "task_verifier.py", "command_learner.py", "startup_greeting.py",
    "wisdom_agent.py",
}


def test_no_new_direct_provider_calls():
    offenders = []
    for p in ROOT.rglob("*.py"):
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith(("tests/", ".pytest_cache", "apply_privacy_patch", "wisdom_patch_bundle")) or "/__pycache__/" in rel:
            continue
        if PROVIDER_HOSTS.search(p.read_text(encoding="utf-8", errors="ignore")) and rel not in KNOWN_LEAKS:
            offenders.append(rel)
    assert not offenders, f"New direct provider calls bypass the privacy gateway: {offenders}"
