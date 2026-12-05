"""Privacy gateway + self-hosted routing tests."""
import asyncio
import os

import pytest

from backend.privacy import gateway as g
from backend.providers import local_llm
from backend.providers.router import AIRouter, ModelCandidate


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("CLOUD_INFERENCE_POLICY", "CLOUD_CONSENT_DEFAULT", "SELF_HOSTED_LLM_URLS",
              "SELF_HOSTED_LLM_FAST", "SELF_HOSTED_LLM_SMART", "SELF_HOSTED_LLM_KEY",
              "SELF_HOSTED_LLM_TRUST_PUBLIC", "TRAIN_ON_PRIVATE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key_for_routing_0123456789")
    monkeypatch.setenv("COMPUTE_NODES_ENABLED", "false")
    monkeypatch.setattr(local_llm, "_reachable", lambda base: True)
    tok = g.set_cloud_consent(None)  # real default: no consent unless the test grants it
    yield
    g.reset_cloud_consent(tok)


# ── redaction / private blocks ────────────────────────────────────────────────
def test_redacts_secrets_and_pii():
    text = ("key gsk_abcdefghijklmnop1234567890 mail me@x.com phone 9876543210 "
            "PAN ABCDE1234F card 4111 1111 1111 1111 password=hunter2hunter2")
    out, counts = g.redact(text)
    for leaked in ("gsk_abcdef", "me@x.com", "9876543210", "ABCDE1234F", "4111 1111", "hunter2hunter2"):
        assert leaked not in out
    assert {"api_key", "email", "phone", "pan_in", "card", "password"} <= set(counts)


def test_non_luhn_number_not_flagged_as_card():
    out, counts = g.redact("order 1234 5678 9012 3456")
    assert "card" not in counts


def test_private_blocks_removed_for_external_kept_for_self_hosted():
    p = f"intro {g.private_block('MY SECRET MEMORY')} USER MESSAGE:\nhello"
    ext, _ = g.outbound(p, "", "external", "groq")
    assert "MY SECRET MEMORY" not in ext and g.PRIV_OPEN not in ext and "hello" in ext
    loc, _ = g.outbound(p, "", "self_hosted", "local")
    assert "MY SECRET MEMORY" in loc and g.PRIV_OPEN not in loc


def test_owned_remote_tiers_do_not_get_private_context():
    p = g.private_block("PRIVATE") + " ok"
    for tier in ("compute_node", "own_model", "self_hosted_public"):
        out, _ = g.outbound(p, "", tier, "x")
        assert "PRIVATE" not in out


def test_training_sanitizer():
    t = g.sanitize_for_training(g.private_block("diary") + " hi me@x.com")
    assert "diary" not in t and "me@x.com" not in t


# ── policy ────────────────────────────────────────────────────────────────────
def test_policy_matrix(monkeypatch):
    assert g.policy() == "consent" and g.external_allowed() is False
    tok = g.set_cloud_consent(True)
    assert g.external_allowed() is True
    g.reset_cloud_consent(tok)
    monkeypatch.setenv("CLOUD_INFERENCE_POLICY", "local_only")
    tok = g.set_cloud_consent(True)
    assert g.external_allowed() is False  # consent can never override local_only
    g.reset_cloud_consent(tok)
    monkeypatch.setenv("CLOUD_INFERENCE_POLICY", "open")
    assert g.external_allowed() is True
    monkeypatch.setenv("CLOUD_INFERENCE_POLICY", "consent")
    monkeypatch.setenv("CLOUD_CONSENT_DEFAULT", "true")
    assert g.external_allowed() is True
    tok = g.set_cloud_consent(False)  # explicit per-request deny beats the default
    assert g.external_allowed() is False
    g.reset_cloud_consent(tok)


def test_middleware_sets_consent_per_request():
    seen = []

    async def app(scope, receive, send):
        seen.append(g.external_allowed())

    mw = g.CloudConsentMiddleware(app)

    async def run(headers):
        await mw({"type": "http", "headers": headers}, None, None)

    asyncio.run(run([(b"x-wisdom-cloud-consent", b"allow")]))
    asyncio.run(run([]))
    asyncio.run(run([(b"x-wisdom-cloud-consent", b"deny")]))
    assert seen == [True, False, False]


def test_context_executor_propagates_consent():
    ex = g.make_context_executor(2)
    tok = g.set_cloud_consent(True)
    try:
        assert ex.submit(g.external_allowed).result() is True
    finally:
        g.reset_cloud_consent(tok)
        ex.shutdown()


# ── router integration ────────────────────────────────────────────────────────
def test_external_blocked_without_consent(monkeypatch):
    r = AIRouter()
    assert r._select_candidates("default", vision=False) == []
    tok = g.set_cloud_consent(True)
    try:
        assert any(c.source_tier == "external" for c in r._select_candidates("default", vision=False))
    finally:
        g.reset_cloud_consent(tok)


def test_local_only_blocks_even_with_consent(monkeypatch):
    monkeypatch.setenv("CLOUD_INFERENCE_POLICY", "local_only")
    tok = g.set_cloud_consent(True)
    try:
        assert AIRouter()._select_candidates("default", vision=False) == []
    finally:
        g.reset_cloud_consent(tok)


def test_self_hosted_is_first_and_task_aware(monkeypatch):
    monkeypatch.setenv("SELF_HOSTED_LLM_URLS", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("SELF_HOSTED_LLM_FAST", "small")
    monkeypatch.setenv("SELF_HOSTED_LLM_SMART", "big")
    r = AIRouter()
    tok = g.set_cloud_consent(True)
    try:
        c = r._select_candidates("reasoning", vision=False)
        assert c[0].source_tier == "self_hosted" and c[0].model_id == "big"
        c = r._select_candidates("planning", vision=False)
        assert c[0].source_tier == "self_hosted" and c[0].model_id == "small"
    finally:
        g.reset_cloud_consent(tok)
    # without consent the self-hosted model is the ONLY route
    c = r._select_candidates("reasoning", vision=False)
    assert c and all(x.source_tier == "self_hosted" for x in c)


def test_unreachable_self_hosted_is_skipped(monkeypatch):
    monkeypatch.setenv("SELF_HOSTED_LLM_URLS", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("SELF_HOSTED_LLM_FAST", "small")
    monkeypatch.setattr(local_llm, "_reachable", lambda base: False)
    assert AIRouter()._select_candidates("default", vision=False) == []


def test_public_endpoint_requires_https_and_key(monkeypatch):
    monkeypatch.setenv("SELF_HOSTED_LLM_URLS", "https://llm.example.com/v1")
    monkeypatch.setenv("SELF_HOSTED_LLM_FAST", "m")
    assert local_llm.get_self_hosted_candidates("default", ModelCandidate) == []
    monkeypatch.setenv("SELF_HOSTED_LLM_KEY", "k" * 20)
    c = local_llm.get_self_hosted_candidates("default", ModelCandidate)
    assert c and c[0].source_tier == "self_hosted_public"  # no private context for public hosts
    assert local_llm.is_private_host("100.101.102.103") and local_llm.is_private_host("box.tailnet.ts.net")
    assert not local_llm.is_private_host("8.8.8.8")


def test_prepare_request_sanitizes_external_but_not_local(monkeypatch):
    r = AIRouter()
    secret = g.private_block("DIARY: I owe money")
    prompt = f"sys {secret}\nUSER MESSAGE:\nmail a@b.com"
    ext = ModelCandidate("groq", "m", ["default"], source_tier="external")
    _, _, payload, *_ = r._prepare_openai_request(ext, prompt, 0.5, 50, "")
    blob = str(payload)
    assert "DIARY" not in blob and "a@b.com" not in blob
    loc = ModelCandidate("selfhosted0", "m", ["default"], source_tier="self_hosted",
                         endpoint_url="http://127.0.0.1:11434/v1/chat/completions")
    url, headers, payload, *_ = r._prepare_openai_request(loc, prompt, 0.5, 50, "")
    assert "DIARY" in str(payload) and url.startswith("http://127.0.0.1")


def test_blocked_message_is_explicit(monkeypatch):
    r = AIRouter()
    out = r.generate("hello world this is a test", no_cache=True)
    assert "Privacy policy" in out


def test_status_exposes_privacy_without_content():
    r = AIRouter()
    s = r.get_status()
    assert "privacy" in s and "self_hosted" in s
    assert "recent" in s["privacy"] and all("prompt" not in e for e in s["privacy"]["recent"])


def test_private_answers_not_used_for_training():
    from backend.providers.router import _skip_training
    assert _skip_training(ModelCandidate("x", "m", [], source_tier="self_hosted")) is True
    assert _skip_training(ModelCandidate("x", "m", [], source_tier="external")) is False


def test_transcribe_blocked_without_consent_allowed_with(monkeypatch):
    import io
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from backend.routers import transcribe
    from backend.dependencies import require_api_auth

    app = FastAPI()
    app.include_router(transcribe.router)
    app.dependency_overrides[require_api_auth] = lambda: None
    app.add_middleware(g.CloudConsentMiddleware)
    c = TestClient(app)
    files = {"audio": ("rec.webm", io.BytesIO(b"short"), "audio/webm")}
    assert c.post("/transcribe", files=files).status_code == 403
    files = {"audio": ("rec.webm", io.BytesIO(b"short"), "audio/webm")}
    r = c.post("/transcribe", files=files, headers={"X-Wisdom-Cloud-Consent": "allow"})
    assert r.status_code == 200 and r.json().get("error") == "audio_too_short"


def test_qwen3_no_think_added_only_for_self_hosted_qwen3():
    r = AIRouter()
    loc = ModelCandidate("selfhosted0", "qwen3:8b", ["default"], source_tier="self_hosted",
                         endpoint_url="http://127.0.0.1:11434/v1/chat/completions")
    _, _, payload, *_ = r._prepare_openai_request(loc, "hello", 0.5, 50, "")
    assert payload["messages"][-1]["content"].endswith("/no_think")
    other = ModelCandidate("selfhosted0", "llama3.2:3b", ["default"], source_tier="self_hosted",
                           endpoint_url="http://127.0.0.1:11434/v1/chat/completions")
    _, _, payload, *_ = r._prepare_openai_request(other, "hello", 0.5, 50, "")
    assert "no_think" not in payload["messages"][-1]["content"]
    ext = ModelCandidate("groq", "qwen3-32b", ["default"], source_tier="external")
    _, _, payload, *_ = r._prepare_openai_request(ext, "hello", 0.5, 50, "")
    assert "no_think" not in payload["messages"][-1]["content"]


def test_docker_and_single_label_hosts_are_private():
    for h in ("host.docker.internal", "ollama", "localhost", "192.168.1.5", "wisdom-brain.tail1234.ts.net"):
        assert local_llm.is_private_host(h), h
    for h in ("example.com", "api.groq.com", "8.8.8.8"):
        assert not local_llm.is_private_host(h), h


# ── cloud gateway (one key, many free providers) ──────────────────────────────
def test_cloud_gateway_is_external_tier_and_consent_gated(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("CLOUD_GATEWAY_URL", "https://wisdom-gateway.example.workers.dev/v1")
    monkeypatch.setenv("CLOUD_GATEWAY_KEY", "g" * 24)
    import security.auth as _sa  # the SSRF guard resolves DNS; the fake host has none in CI
    monkeypatch.setattr(_sa, "resolve_and_validate_remote_url", lambda *a, **k: (True, "", None))
    r = AIRouter()
    assert r._select_candidates("default", vision=False) == []          # no consent -> never used
    tok = g.set_cloud_consent(True)
    try:
        c = r._select_candidates("reasoning", vision=False)
        assert c and c[0].provider_name == "cloudgw" and c[0].source_tier == "external"
        assert c[0].model_id == "smart"
        assert r._select_candidates("planning", vision=False)[0].model_id == "fast"
        _, _, payload, *_ = r._prepare_openai_request(
            c[0], f"{g.private_block('DIARY')} USER MESSAGE:\nmail a@b.com", 0.5, 50, "")
        assert "DIARY" not in str(payload) and "a@b.com" not in str(payload)   # sanitized like any cloud
    finally:
        g.reset_cloud_consent(tok)


def test_self_hosted_still_beats_gateway(monkeypatch):
    monkeypatch.setenv("CLOUD_GATEWAY_URL", "https://wisdom-gateway.example.workers.dev/v1")
    monkeypatch.setenv("CLOUD_GATEWAY_KEY", "g" * 24)
    monkeypatch.setenv("SELF_HOSTED_LLM_URLS", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("SELF_HOSTED_LLM_FAST", "small")
    r = AIRouter()
    tok = g.set_cloud_consent(True)
    try:
        assert r._select_candidates("reasoning", vision=False)[0].source_tier == "self_hosted"
    finally:
        g.reset_cloud_consent(tok)


def test_gateway_only_blocked_message(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("CLOUD_GATEWAY_URL", "https://wisdom-gateway.example.workers.dev/v1")
    monkeypatch.setenv("CLOUD_GATEWAY_KEY", "g" * 24)
    assert "Privacy policy" in AIRouter().generate("hello there, this is a test message", no_cache=True)
