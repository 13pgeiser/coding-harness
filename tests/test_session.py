"""Tests for coding_harness.session."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

from coding_harness.session import (
    DEFAULT_SESSION_FILE,
    SessionStore,
    last_compaction_index,
    read_session_events,
    replay_events,
)


def test_default_session_file() -> None:
    assert DEFAULT_SESSION_FILE == "session.jsonl"


def test_store_append_and_events(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "s.jsonl")
    assert not store.exists
    store.append("user", {"role": "user", "content": "hi"})
    store.record_message({"role": "assistant", "content": "hello"})
    assert store.exists
    assert store.events == [
        {"type": "user", "payload": {"role": "user", "content": "hi"}},
        {"type": "assistant", "payload": {"role": "assistant", "content": "hello"}},
    ]
    lines = (tmp_path / "s.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["type"] == "user"


def test_store_events_returns_copy(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "s.jsonl")
    store.append("user", "x")
    store.events.clear()
    assert len(store.events) == 1


def test_store_loads_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    path.write_text('{"type": "user", "payload": "hi"}\n', encoding="utf-8")
    store = SessionStore(path)
    assert store.events == [{"type": "user", "payload": "hi"}]
    assert store.exists


def test_store_append_creates_parent_dirs(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "nested" / "deep" / "s.jsonl")
    store.append("user", "hi")
    assert store.exists


def test_store_default_path_is_cwd_relative(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    store = SessionStore()
    store.append("user", "hi")
    assert (tmp_path / "session.jsonl").is_file()


def test_record_message_role_fallback(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "s.jsonl")
    store.record_message({"content": "no role"})
    assert store.events[0]["type"] == "message"


def test_record_compaction(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "s.jsonl")
    store.record_compaction("the summary", compacted_count=7)
    assert store.events == [
        {
            "type": "compaction",
            "payload": {"summary": "the summary", "compacted_count": 7},
        }
    ]


def test_last_compaction_index_method(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "s.jsonl")
    assert store.last_compaction_index() is None
    store.append("user", "a")
    store.record_compaction("s1", compacted_count=1)
    store.append("user", "b")
    assert store.last_compaction_index() == 1


def test_delete_removes_file_and_clears(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "s.jsonl")
    store.append("user", "hi")
    store.delete()
    assert not store.exists
    assert store.events == []
    store.delete()  # idempotent


def test_read_session_events_missing_file(tmp_path: Path) -> None:
    assert read_session_events(tmp_path / "nope.jsonl") == []


def test_read_session_events_tolerates_corrupt_lines(tmp_path: Path) -> None:
    path = tmp_path / "s.jsonl"
    path.write_text(
        '{"type": "user", "payload": "ok"}\n'
        '{"type": "user", "payload": "partial\n'
        "\n"
        "not json\n"
        "[1, 2]\n"
        '{"type": "assistant", "payload": "fine"}\n',
        encoding="utf-8",
    )
    events = read_session_events(path)
    assert [e["type"] for e in events] == ["user", "assistant"]


def test_last_compaction_index_function() -> None:
    events = [
        {"type": "user", "payload": "a"},
        {"type": "compaction", "payload": {}},
        {"type": "user", "payload": "b"},
        {"type": "compaction", "payload": {}},
    ]
    assert last_compaction_index(events) == 3
    assert last_compaction_index(iter(events)) == 3
    assert last_compaction_index([]) is None
    assert last_compaction_index([{"type": "user", "payload": "a"}]) is None


def test_replay_events_skips_compaction_markers() -> None:
    events = [
        {"type": "system", "payload": {"role": "system", "content": ""}},
        {"type": "user", "payload": {"role": "user", "content": "goal"}},
        {"type": "compaction", "payload": {"summary": "s", "compacted_count": 1}},
        {
            "type": "system",
            "payload": {
                "role": "system",
                "content": "[Context compaction summary]\n\ns",
            },
        },
        {"type": "tool", "payload": {"role": "tool", "content": "out"}},
        {"type": "mystery", "payload": {"role": "user", "content": "?"}},
        {"type": "user", "payload": "not a dict"},
    ]
    messages = replay_events(events)
    assert [cast("dict[str, Any]", m)["role"] for m in messages] == [
        "system",
        "user",
        "system",
        "tool",
    ]


def test_replay_events_empty() -> None:
    assert replay_events([]) == []


def test_rewrite_replaces_log_with_messages(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "s.jsonl")
    store.append("user", "old")
    store.rewrite(
        [
            {"role": "system", "content": ""},
            {"role": "user", "content": "goal"},
            {"role": "system", "content": "[Context compaction summary]\n\ns"},
        ]
    )
    assert store.events == [
        {"type": "system", "payload": {"role": "system", "content": ""}},
        {"type": "user", "payload": {"role": "user", "content": "goal"}},
        {
            "type": "system",
            "payload": {
                "role": "system",
                "content": "[Context compaction summary]\n\ns",
            },
        },
    ]
    # The file on disk matches the in-memory log.
    assert [
        json.loads(line)["type"]
        for line in (tmp_path / "s.jsonl").read_text().splitlines()
    ] == [
        "system",
        "user",
        "system",
    ]


def test_rewrite_copies_messages(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "s.jsonl")
    messages = [{"role": "tool", "tool_call_id": "1", "content": "full"}]
    store.rewrite(messages)
    messages[0]["content"] = "mutated"
    assert store.events[0]["payload"]["content"] == "full"


def test_record_message_copies_message(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "s.jsonl")
    message = {"role": "tool", "tool_call_id": "1", "content": "full"}
    store.record_message(message)
    message["content"] = "[pruned: repeated tool result omitted]"
    assert store.events[0]["payload"]["content"] == "full"


def test_sync_pruned_rewrites_from_live_messages(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "s.jsonl")
    store.record_message({"role": "tool", "tool_call_id": "1", "content": "first"})
    store.record_message({"role": "tool", "tool_call_id": "2", "content": "second"})
    live = [
        {"role": "tool", "tool_call_id": "1", "content": "first"},
        {
            "role": "tool",
            "tool_call_id": "2",
            "content": "[pruned: repeated tool result omitted]",
        },
    ]
    store.sync_pruned(live)
    assert [e["payload"]["content"] for e in store.events] == [
        "first",
        "[pruned: repeated tool result omitted]",
    ]
    # A resumed replay sees the pruned history, not the full results.
    assert [m["content"] for m in replay_events(store.events)] == [
        "first",
        "[pruned: repeated tool result omitted]",
    ]
