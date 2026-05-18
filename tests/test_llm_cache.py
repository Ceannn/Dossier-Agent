from __future__ import annotations

import sys
from types import SimpleNamespace

from dossier_agent.services.llm import OpenAIClient
from dossier_agent.services.provider_cache import SQLiteProviderCacheStore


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


def test_sqlite_provider_cache_survives_new_client_instance(monkeypatch, tmp_path) -> None:
    calls = {"count": 0}

    class FakeCompletions:
        def create(self, **kwargs):
            calls["count"] += 1
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"cached": true}'))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            )

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    cache_path = tmp_path / "provider_cache.sqlite3"
    first = OpenAIClient(
        api_key="test",
        model="gpt-test",
        cache_store=SQLiteProviderCacheStore(str(cache_path), ttl_hours=168),
    )
    second = OpenAIClient(
        api_key="test",
        model="gpt-test",
        cache_store=SQLiteProviderCacheStore(str(cache_path), ttl_hours=168),
    )

    assert first._chat("system", "user") == '{"cached": true}'
    assert second._chat("system", "user") == '{"cached": true}'
    assert calls["count"] == 1
    assert first.pop_provider_call_record().cache_status == "miss"
    assert second.pop_provider_call_record().cache_status == "hit"


def test_provider_cache_ttl_expiry_triggers_miss(monkeypatch, tmp_path) -> None:
    calls = {"count": 0}

    class FakeCompletions:
        def create(self, **kwargs):
            calls["count"] += 1
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=f"response-{calls['count']}"))],
                usage=SimpleNamespace(prompt_tokens=2, completion_tokens=3, total_tokens=5),
            )

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    cache_path = tmp_path / "provider_cache.sqlite3"
    first = OpenAIClient(api_key="test", model="gpt-test", cache_store=SQLiteProviderCacheStore(str(cache_path), ttl_hours=-1))
    second = OpenAIClient(api_key="test", model="gpt-test", cache_store=SQLiteProviderCacheStore(str(cache_path), ttl_hours=-1))

    assert first._chat("system", "user") == "response-1"
    assert second._chat("system", "user") == "response-2"
    assert calls["count"] == 2


def test_provider_call_record_captures_usage_and_estimated_cost(monkeypatch) -> None:
    class FakeCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
                usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
            )

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    client = OpenAIClient(
        api_key="test",
        model="gpt-test",
        response_cache_max_items=8,
        pricing={"gpt-test": {"input_per_1m": 1.0, "output_per_1m": 2.0}},
    )

    client._chat("system", "user")
    record = client.pop_provider_call_record()

    assert record.cache_status == "miss"
    assert record.prompt_tokens == 1000
    assert record.completion_tokens == 500
    assert record.total_tokens == 1500
    assert record.estimated_cost_usd == 0.002


def test_provider_call_record_leaves_cost_empty_without_usage(monkeypatch) -> None:
    class FakeCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
            )

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    client = OpenAIClient(
        api_key="test",
        model="gpt-test",
        response_cache_max_items=0,
        pricing={"gpt-test": {"input_per_1m": 1.0, "output_per_1m": 2.0}},
    )

    client._chat("system", "user")
    record = client.pop_provider_call_record()

    assert record.prompt_tokens is None
    assert record.completion_tokens is None
    assert record.total_tokens is None
    assert record.estimated_cost_usd is None
