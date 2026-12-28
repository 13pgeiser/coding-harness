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
        """Record one chat message, tagged with its ``role``."""
        self.append(str(message.get("role", "message")), message)

    def record_compaction(self, summary: str, *, compacted_count: int) -> None:
        """Record a compaction event with its summary and drop count."""
        self.append(
            "compaction",
            {"summary": summary, "compacted_count": compacted_count},
        )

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
