"""Shared fixtures: every test is isolated from disk, real APIs and real sleeping."""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from neuroroute import clients, config


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "USAGE_LOG", tmp_path / "usage.jsonl")
    monkeypatch.delenv("NEUROROUTE_NO_CACHE", raising=False)
    monkeypatch.setattr(clients, "_limiters", {})
    monkeypatch.setattr(clients, "_groq_client", None)
    monkeypatch.setattr(clients, "_gemini_client", None)
    sleeps: list[float] = []
    monkeypatch.setattr(clients, "_sleep", sleeps.append)
    # No real web search in unit tests: the tavily library is replaced by a client that
    # refuses to search, unless a test installs its own fake.
    class _BlockedTavilyClient:
        def __init__(self, *a, **k):
            pass

        def search(self, *a, **k):
            raise RuntimeError("real Tavily calls are blocked in unit tests")

    monkeypatch.setitem(sys.modules, "tavily", SimpleNamespace(TavilyClient=_BlockedTavilyClient))
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    return SimpleNamespace(tmp=tmp_path, sleeps=sleeps)


def chat_response(content="Paris.", tokens_in=12, tokens_out=3, finish_reason="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=tokens_in, completion_tokens=tokens_out),
    )


class FakeGroq:
    """Stands in for groq.Groq: records calls, returns/raises from `side_effect`."""

    def __init__(self, side_effect):
        self.calls: list[dict] = []
        self._effects = list(side_effect) if isinstance(side_effect, list) else None
        self._single = side_effect
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        effect = self._effects.pop(0) if self._effects is not None else self._single
        if isinstance(effect, Exception):
            raise effect
        return effect


@pytest.fixture
def fake_groq(monkeypatch):
    def install(side_effect):
        fake = FakeGroq(side_effect)
        monkeypatch.setattr(clients, "_get_groq_client", lambda: fake)
        return fake

    return install
