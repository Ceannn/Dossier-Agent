from __future__ import annotations

import sys
from types import SimpleNamespace

from dossier_agent.services.llm import OpenAIClient


def test_openai_client_caches_identical_chat_requests(monkeypatch) -> None:
    calls = {"count": 0}

    class FakeCompletions:
        def create(self, **kwargs):
            calls["count"] += 1
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content='{"ok": true}')
                    )
                ]
            )

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    client = OpenAIClient(api_key="test", model="gpt-test", response_cache_max_items=8)

    first = client._chat("system", "user", reasoning_effort="high")
    second = client._chat("system", "user", reasoning_effort="high")

    assert first == second == '{"ok": true}'
    assert calls["count"] == 1


def test_openai_client_cache_can_be_disabled(monkeypatch) -> None:
    calls = {"count": 0}

    class FakeCompletions:
        def create(self, **kwargs):
            calls["count"] += 1
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=f"response-{calls['count']}")
                    )
                ]
            )

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    client = OpenAIClient(api_key="test", model="gpt-test", response_cache_max_items=0)

    assert client._chat("system", "user") == "response-1"
    assert client._chat("system", "user") == "response-2"
    assert calls["count"] == 2
