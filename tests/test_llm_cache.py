from __future__ import annotations

import sys
from types import SimpleNamespace

from dossier_agent.services.llm import OpenAIClient
from dossier_agent.services.provider_cache import SQLiteProviderCacheStore
from dossier_agent.services.provider_replay import SQLiteProviderReplayStore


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


def test_provider_replay_records_response_and_replays_without_provider(monkeypatch, tmp_path) -> None:
    calls = {"count": 0}

    class FakeCompletions:
        def create(self, **kwargs):
            calls["count"] += 1
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=f"recorded-{calls['count']}"))],
                usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7, total_tokens=18),
            )

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    replay_path = tmp_path / "provider_replay.sqlite3"
    recorder = OpenAIClient(
        api_key="test",
        model="gpt-test",
        response_cache_max_items=0,
        replay_store=SQLiteProviderReplayStore(str(replay_path)),
        provider_replay_mode="record",
    )
    assert recorder._chat("system", "user") == "recorded-1"

    class FailingCompletions:
        def create(self, **kwargs):  # pragma: no cover - should not be called
            raise AssertionError("provider should not be called in replay mode")

    class FailingOpenAI:
        def __init__(self, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=FailingCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FailingOpenAI))
    replay = OpenAIClient(
        api_key="test",
        model="gpt-test",
        response_cache_max_items=0,
        replay_store=SQLiteProviderReplayStore(str(replay_path)),
        provider_replay_mode="replay",
    )
    assert replay._chat("system", "user") == "recorded-1"
    record = replay.pop_provider_call_record()
    assert record.cache_status == "hit"
    assert record.prompt_tokens == 11
    assert calls["count"] == 1


def test_provider_replay_miss_raises_before_provider_call(monkeypatch, tmp_path) -> None:
    calls = {"count": 0}

    class FakeCompletions:
        def create(self, **kwargs):  # pragma: no cover - should not be called
            calls["count"] += 1
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="unexpected"))])

    class FakeOpenAI:
        def __init__(self, **kwargs) -> None:
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
    replay = OpenAIClient(
        api_key="test",
        model="gpt-test",
        response_cache_max_items=0,
        replay_store=SQLiteProviderReplayStore(str(tmp_path / "provider_replay.sqlite3")),
        provider_replay_mode="replay",
    )

    try:
        replay._chat("system", "missing")
    except RuntimeError as exc:
        assert "Provider replay miss" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected replay miss")
    record = replay.pop_provider_call_record()
    assert record.status == "error"
    assert calls["count"] == 0
