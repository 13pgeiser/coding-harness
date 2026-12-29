"""Resumable sessions: a durable event log of one agent run.

Every exchange of the agent loop is appended to a session file as a
JSON object per line (JSONL), tagged with its type (``system``,
``user``, ``assistant``, ``tool``, ``compaction`` and so on). The
file is written atomically on every append (temp file + rename) so a
crash never leaves a half-written line behind. When the harness
starts and the file already exists, the user is asked whether to
resume; a resumed run replays the recorded exchanges into the
message history, and the log keeps growing from there. When the
program exits cleanly the file is deleted; an aborted run (crash,
Ctrl-C, SIGTERM) leaves it behind for the next start.

The log is a mirror of the live history, not an append-only diary:
messages are stored as copies, a guard prune rewrites the log from
the pruned live list (:meth:`SessionStore.sync_pruned`), and a
compaction rewrites it from the compacted history
(:meth:`SessionStore.rewrite`). A resumed run therefore replays
exactly what the model last saw.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable

    from openai.types.chat import ChatCompletionMessageParam

__all__ = [
    "DEFAULT_SESSION_FILE",
    "SessionStore",
    "last_compaction_index",
    "read_session_events",
    "replay_events",
]

#: Default session file, in the current directory.
DEFAULT_SESSION_FILE = "session.jsonl"

#: Event types that carry a chat message and can be replayed into the
#: history. ``compaction`` events are markers, not messages: a
#: compaction replaces history rather than adding to it.
_REPLAYABLE_TYPES = frozenset({"system", "user", "assistant", "tool"})


class SessionStore:
    """Append-only JSONL event log for one session.

    Each event is a dict with a ``type`` tag and a ``payload`` (the
    message dict, tool-call info, summary text, ...). Appends rewrite
    the whole file atomically, which keeps the file crash-safe at the
    cost of an O(n) rewrite per event — acceptable for a session
    whose history is itself rewritten by compaction.
    """

    def __init__(self, path: str | Path = DEFAULT_SESSION_FILE) -> None:
        """Create a store bound to ``path`` (created lazily on append)."""
        self.path = Path(path)
        self._events: list[dict[str, Any]] = []
        if self.path.is_file():
            self._events = read_session_events(self.path)

    @property
    def exists(self) -> bool:
        """Return ``True`` when a session file is present on disk."""
        return self.path.is_file()

    @property
    def events(self) -> list[dict[str, Any]]:
        """Return a copy of the events recorded so far."""
        return list(self._events)

    def append(self, event_type: str, payload: Any) -> None:  # noqa: ANN401
        """Append one event and flush it to disk atomically."""
        self._events.append({"type": event_type, "payload": payload})
        self._flush()

    def record_message(self, message: dict[str, Any]) -> None:
        """Record one chat message, tagged with its ``role``.

        The message is copied, so mutating the live history later
        (e.g. guard pruning a tool result in place) cannot rewrite
        what was already recorded.
        """
        self.append(str(message.get("role", "message")), dict(message))

    def sync_pruned(self, messages: list[dict[str, Any]]) -> None:
        """Replace the log with ``messages`` after a guard prune.

        The guard prunes repetitive tool results in place in the live
        history; without a sync the append-only log would keep the
        full results the model no longer sees. Rewriting from the
        live list keeps the session file a faithful mirror of the
        history, so compaction and resume never resurrect pruned
        content.
        """
        self.rewrite(messages)

    def record_compaction(self, summary: str, *, compacted_count: int) -> None:
        """Record a compaction event with its summary and drop count."""
        self.append(
            "compaction",
            {"summary": summary, "compacted_count": compacted_count},
        )

    def rewrite(self, messages: list[dict[str, Any]]) -> None:
        """Replace the whole log with ``messages``, one event per message.

        Used after compaction: the log is rebuilt from the live
        history (protected prefix + summary + recent messages) so a
        resumed run replays exactly what the model will see, instead
        of the full pre-compaction history. ``messages`` are stored
        as-is (copied), so later mutation of the live list does not
        leak into the log.
        """
        self._events = [
            {"type": str(message.get("role", "message")), "payload": dict(message)}
            for message in messages
        ]
        self._flush()

    def last_compaction_index(self) -> int | None:
        """Return the index of the last compaction event, or ``None``."""
        return last_compaction_index(self._events)

    def _flush(self) -> None:
        """Rewrite the session file atomically from ``self._events``."""
        if str(self.path.parent) not in ("", "."):
            self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_name(f".{self.path.name}.tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            for event in self._events:
                handle.write(json.dumps(event, default=str, sort_keys=True) + "\n")
        tmp_path.replace(self.path)

    def delete(self) -> None:
        """Remove the session file (clean exit) and clear the log."""
        self._events.clear()
        with contextlib.suppress(FileNotFoundError):
            self.path.unlink()


def read_session_events(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL session file, tolerating corrupt trailing lines.

    A crash may leave a partial last line; malformed lines are
    skipped rather than aborting the resume.
    """
    events: list[dict[str, Any]] = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return events
    for line in lines:
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return events


def last_compaction_index(events: Iterable[dict[str, Any]]) -> int | None:
    """Return the index of the last ``compaction`` event, or ``None``."""
    materialised = list(events)
    for index in range(len(materialised) - 1, -1, -1):
        if materialised[index].get("type") == "compaction":
            return index
    return None


def replay_events(
    events: Iterable[dict[str, Any]],
) -> list[ChatCompletionMessageParam]:
    """Rebuild the message history from recorded session events.

    Only replayable message events (``system``/``user``/``assistant``/
    ``tool``) are returned, in order. ``compaction`` events are
    markers, not messages, and are skipped: the summary they produce
    is recorded as a separate ``system`` message event, which is
    replayed like any other message.
    """
    messages: list[ChatCompletionMessageParam] = []
    for event in events:
        event_type = event.get("type")
        if event_type not in _REPLAYABLE_TYPES:
            continue
        payload = event.get("payload")
        if isinstance(payload, dict):
            messages.append(payload)  # type: ignore[arg-type]
    return messages
