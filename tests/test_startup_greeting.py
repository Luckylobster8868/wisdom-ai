"""startup_greeting must use AIRouter + the privacy gateway, never a provider directly."""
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
    "\U0001F512 Privacy policy (consent) blocked cloud models for this request",
    "\U0001F50C Self-hosted model is configured but unreachable.",
    "\u26a0\ufe0f No AI provider API keys or active compute nodes are configured.",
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
