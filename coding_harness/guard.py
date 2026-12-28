"""Loop detection and recovery for the agent loop.

The model can get stuck repeating the same failing edit or re-running a
broken test. This module is the harness's referee: it watches every
tool call *before* it runs, and every result *after* it runs, and
decides whether the model is going in circles.

Three detectors run on every call:

- **Identical action** — the tool name and its (canonicalised)
  arguments are compared with the immediately preceding same-name
  calls, counting only the trailing consecutive run (interleaved
  different actions break the run). A call whose similarity reaches
  :data:`SIMILARITY_THRESHOLD` for :data:`REPEAT_LIMIT` consecutive
  attempts is blocked. Read-only tools (``read_file``) count only on
  an exact match, so reading different files or different line ranges
  is never mistaken for a loop.
- **State oscillation** — files touched by ``write_file`` /
  ``edit_file`` are hashed (SHA-256) before and after each mutation.
  If a file returns to a state seen two mutations earlier (A → B → A)
  the model is toggling between two states.
- **Error signature** — tool results are normalised into a stable
  signature (addresses, timestamps, counters and line numbers removed)
  and the same signature seen :data:`ERROR_LIMIT` times in a row means
  the current approach is failing.

A detection returns a :class:`LoopDetection` instead of a tool result.
The agent loop renders it as a red box and appends it to the
conversation as a ``system`` message, so the model sees the
intervention and can pick a different approach. Repeatedly blocked
identical actions escalate: after :data:`ESCALATION_LIMIT` blocks of
the same action the harness stops blocking and lets the call through
once, so a legitimate retry is never denied forever.

Context pruning is deliberately *not* done here: the guard only
reports, and the agent loop prunes only the repetitive tool results
that preceded the detection (see :func:`prune_messages`), keeping
assistant messages and the earliest occurrence intact.

Robustness is the priority: file reads go through :func:`file_hash`,
which returns ``None`` (a distinct "no state") for missing or
unreadable files instead of raising, and
:func:`canonicalize_args` handles arbitrary model-supplied argument
values. The guard must never crash the agent loop.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

__all__ = [
    "ACTION_SIMILARITY_THRESHOLD",
    "ERROR_LIMIT",
    "ESCALATION_LIMIT",
    "HISTORY_LIMIT",
    "REPEAT_LIMIT",
    "LoopDetection",
    "LoopGuard",
    "OscillationState",
    "action_key",
    "canonicalize_args",
    "error_signature",
    "file_hash",
    "format_detection",
    "normalise_text",
    "prune_messages",
    "state_fingerprint",
]

#: Similarity (``difflib.SequenceMatcher`` ratio) at or above which two
#: calls count as "almost the same" action.
ACTION_SIMILARITY_THRESHOLD = 0.9
#: Consecutive almost-identical calls (including the blocked one) that
#: trigger an identical-action detection. The first three repetitions
#: run; the fourth is blocked.
REPEAT_LIMIT = 4
#: Consecutive identical error signatures that trigger a detection.
ERROR_LIMIT = 4
#: Consecutive blocks of the same action after which the next attempt
#: is allowed through once (a legitimate retry must never be denied
#: forever).
ESCALATION_LIMIT = 3
#: How many recent tool actions the guard remembers for the
#: identical-action and error detectors. The oscillation detector
#: needs only the last two states per file, so this bounds memory.
HISTORY_LIMIT = 64

# Tool names that mutate files, and the argument names that carry the
# target path (the dispatch layer in ``tool.py`` accepts aliases).
_MUTATING_TOOLS = frozenset({"write_file", "edit_file"})
# Read-only tools whose *distinct* arguments are exploration, not a
# loop: only an exact repeat counts for them. Their shared argument
# shape makes a whole-JSON similarity score useless — e.g.
# ``read_file:{"path": "coding_harness/main.py"}`` vs ``.../tool.py``
# scores 0.91 (the fixed ``read_file:{"path": "`` prefix dominates),
# so reading three different source files looked "almost identical".
_READ_ONLY_TOOLS = frozenset({"read_file"})
_PATH_ARG_NAMES = ("path", "file_path", "filepath", "filename")

# Order matters: longer / more specific patterns first.
_NORMALISE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"0x[0-9a-fA-F]+"), "0xADDR"),
    (re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b"), "<TS>"),
    (re.compile(r"\b\d{4}-\d{2}-\d{2}\b"), "<DATE>"),
    (re.compile(r"Traceback \(most recent call last\):"), "TRACEBACK"),
    (re.compile(r'^\s*File "[^"]+", line \d+, in .*$\n?', re.MULTILINE), ""),
    (re.compile(r"\b\d+\.\d+\b"), "<NUM>"),
    (re.compile(r"\b\d+\b"), "<N>"),
)

# A bare Python ``module.Class: message`` / ``NameError: name ...`` line.
# It is only treated as a signature when it is a well-known exception
# name, so free-form output (e.g. a tool's own error text) stays literal.
_EXCEPTION_NAMES = frozenset(
    {
        "AssertionError",
        "AttributeError",
        "BrokenPipeError",
        "ConnectionError",
        "ConnectionRefusedError",
        "FileNotFoundError",
        "ImportError",
        "IndexError",
        "InterruptedError",
        "KeyError",
        "ModuleNotFoundError",
        "NameError",
        "NotImplementedError",
        "OSError",
        "OverflowError",
        "PermissionError",
        "RuntimeError",
        "StopIteration",
        "TimeoutError",
        "TypeError",
        "ValueError",
        "ZeroDivisionError",
    },
)
_ERROR_PREFIXES = ("Error executing ", "Unknown tool: ", "Error: ")
_ERROR_LINE = re.compile(r"^([A-Za-z_][\w.]*): (.*)$", re.MULTILINE)

#: Sentinel distinguishing "path argument not found" from a path value
#: that is itself falsy (e.g. an empty string).
_MISSING = object()


@dataclass(frozen=True)
class LoopDetection:
    """A single loop detection, ready to show the user and the model."""

    kind: str
    message: str
    #: Action key of the blocked call (identical-action only).
    action_key: str | None = None
    #: Number of times the action has been blocked (identical-action).
    blocked_count: int = 0
    #: Consecutive error signatures (error-signature only).
    error_count: int = 0
    #: First failing tool result, for the escalation hint (error-only).
    first_result: str | None = None

    @property
    def is_blocked(self) -> bool:
        """Whether the triggering call must not be executed."""
        return self.kind == "identical_action"


@dataclass(frozen=True)
class OscillationState:
    """State of one file's oscillation detector."""

    path: str
    before: str | None
    after: str | None


def normalise_text(text: str) -> str:
    """Normalise volatile parts of a tool result for signature matching.

    Collapses whitespace, strips ANSI escape codes, and replaces
    hex addresses, timestamps, dates and numbers with placeholders so
    the same failure reported with different line numbers, counters
    or memory addresses still matches. Never raises.
    """
    cleaned = re.sub(r"\x1b\[[0-9;]*m", "", text)
    cleaned = cleaned.strip()
    for pattern, replacement in _NORMALISE_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return " ".join(cleaned.split())


def canonicalize_args(args: Any) -> str:  # noqa: ANN401
    """Return a canonical string form of tool arguments for comparison.

    Dict keys are sorted and whitespace is stripped from string values
    (so ``"echo x"`` and ``" echo x "`` compare equal), so two calls
    that differ only in JSON key order or padding count as identical.
    Non-dict arguments are stringified defensively.
    """
    if isinstance(args, dict):
        return _canonical_dict(args)
    return json.dumps(args, sort_keys=True, default=str)


def _canonical_dict(args: dict[Any, Any]) -> str:
    cleaned: dict[str, Any] = {}
    for key in sorted(args, key=str):
        value = args[key]
        if isinstance(value, str):
            value = value.strip()
        cleaned[str(key)] = value
    return json.dumps(cleaned, sort_keys=True, default=str)


def action_key(name: str, args: Any) -> str:  # noqa: ANN401
    """Return the comparable key for a tool call (name + canonical args)."""
    return f"{name}:{canonicalize_args(args)}"


def _extract_error_lines(text: str) -> list[str]:
    """Return the normalised exception lines of a result, if any."""
    found: list[str] = []
    for line in text.splitlines():
        match = _ERROR_LINE.match(line)
        if match:
            name, message = match.groups()
            if name.split(".")[-1] in _EXCEPTION_NAMES:
                found.append(normalise_text(f"{name}: {message}"))
    return found


def error_signature(result: str) -> str | None:
    """Return a stable signature for a failing tool result, or ``None``.

    A result is "failing" when it starts with a tool-error prefix,
    contains a Python exception line, or has ``STDERR:`` followed by
    non-empty content. The signature is the normalisation of the
    exception lines, or of the whole result, with the ``STDOUT:`` /
    ``STDERR:`` markers stripped.
    """
    text = result.strip()
    if not text or text.startswith(_ERROR_PREFIXES):
        return normalise_text(text) if text else None
    _stdout_part, _, stderr_part = (
        text.removeprefix("STDOUT:").partition("STDERR:")
        if text.startswith("STDOUT:")
        else text.partition("STDERR:")
    )
    if stderr_part.strip():
        lines = _extract_error_lines(stderr_part)
        return "\n".join(lines) if lines else normalise_text(stderr_part.strip())
    # No STDERR content and no error prefix: only a real exception
    # line makes this a failing result.
    lines = _extract_error_lines(text)
    return "\n".join(lines) if lines else None


def file_hash(path: str | Path) -> str | None:
    """Return the SHA-256 hex digest of a file's bytes, or ``None``.

    ``None`` covers missing, unreadable and non-regular files: the
    guard treats "no state" as a distinct state rather than failing.
    Never raises.
    """
    target = Path(path)
    if not target.is_file():
        return None
    return hashlib.sha256(target.read_bytes()).hexdigest()


def _path_arg(args: Any) -> Any:  # noqa: ANN401
    """Return the first path-like argument value, or ``_MISSING``."""
    if not isinstance(args, dict):
        return _MISSING
    for name in _PATH_ARG_NAMES:
        if name in args:
            return args[name]
    return _MISSING


def _target_path(args: Any) -> str | None:  # noqa: ANN401
    """Return the string path a mutating call targets, or ``None``."""
    value = _path_arg(args)
    if value is _MISSING or not isinstance(value, str) or not value.strip():
        return None
    return value.strip()


def state_fingerprint(state: OscillationState) -> str:
    """Return a stable fingerprint for one file state (``before``+``after``)."""
    return f"{state.path}:{state.before or ''}->{state.after or ''}"


def _similarity(a: str, b: str) -> float:
    """Similarity ratio of two action keys, without allocating a matcher."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def format_detection(detection: LoopDetection) -> str:
    """Return the user-facing text for a detection (red-box content)."""
    return detection.message


@dataclass
class LoopGuard:
    """Stateful loop detector for one agent run.

    Call :meth:`check` before executing a tool call (it may block the
    call) and :meth:`observe_result` after one runs. The guard is a
    referee, not a sandbox: it never executes tools itself and never
    raises, so the agent loop can trust it to be called unconditionally.

    ``repeat_limit``, ``error_limit`` and ``similarity_threshold``
    are constructor parameters (defaulting to the module constants)
    so tests and future tuning can change the thresholds without
    monkeypatching globals.
    """

    repeat_limit: int = REPEAT_LIMIT
    error_limit: int = ERROR_LIMIT
    similarity_threshold: float = ACTION_SIMILARITY_THRESHOLD
    _history: list[str] = field(default_factory=list)
    _error_run: list[str] = field(default_factory=list)
    _error_run_count: int = 0
    _blocked: dict[str, int] = field(default_factory=dict)
    _states: dict[str, OscillationState] = field(default_factory=dict)
    _pending_oscillation: dict[str, str | None] = field(default_factory=dict)

    def check(
        self,
        name: str,
        args: Any,  # noqa: ANN401
    ) -> LoopDetection | None:
        """Return a detection for this call, or ``None`` to run it.

        The identical-action detector runs first. A repeated call is
        blocked only once it has reached ``repeat_limit`` consecutive
        similar attempts (the trailing run of same-tool calls; see
        :meth:`_consecutive_run`); while blocked, the block count escalates and
        after ``ESCALATION_LIMIT`` blocks the call is allowed through
        once (the history is then reset) so a legitimate retry is
        never denied forever. Blocked calls are *not* recorded in the
        history, so a blocked repeat does not extend its own run.
        """
        key = action_key(name, args)
        similar = self._consecutive_run(name, key)
        if self._history and similar + 1 >= self.repeat_limit:
            blocked = self._blocked.get(key, 0) + 1
            self._blocked[key] = blocked
            if blocked > ESCALATION_LIMIT:
                self._blocked.pop(key, None)
                self._history.clear()
                return None
            return LoopDetection(
                kind="identical_action",
                message=(
                    f"Blocked repeated {name} call (attempt "
                    f"{similar + 1}): you have already tried this "
                    f"almost-identical action {similar} time(s) in a row. "
                    "Stop and try a completely different approach."
                ),
                action_key=key,
                blocked_count=blocked,
            )
        return None

    def _consecutive_run(self, name: str, key: str) -> int:
        """Count the trailing run of same-name calls similar to ``key``.

        Walks ``_history`` backwards, stopping at the first entry of a
        different tool or one that is not similar, so a call only
        extends the run it immediately follows. Read-only tools match
        exactly: differing paths or line ranges are different
        exploration, not a loop.
        """
        count = 0
        for previous in reversed(self._history):
            if not previous.startswith(name + ":"):
                break
            if name in _READ_ONLY_TOOLS:
                if previous != key:
                    break
            elif _similarity(previous, key) < self.similarity_threshold:
                break
            count += 1
        return count

    def record_action(self, name: str, args: Any) -> None:  # noqa: ANN401
        """Record an executed call for the identical-action detector."""
        key = action_key(name, args)
        self._blocked.pop(key, None)
        self._history.append(key)
        if len(self._history) > HISTORY_LIMIT:
            del self._history[: len(self._history) - HISTORY_LIMIT]

    def note_mutation(self, name: str, args: Any) -> None:  # noqa: ANN401
        """Remember a file's pre-mutation state for oscillation detection.

        Called before a ``write_file``/``edit_file`` executes. Non-
        mutating tools and calls without a usable path are ignored.
        """
        if name not in _MUTATING_TOOLS:
            return
        target = _target_path(args)
        if target is None:
            return
        self._pending_oscillation[target] = file_hash(target)

    def observe_result(
        self,
        name: str,
        args: Any,  # noqa: ANN401
        result: str,
    ) -> LoopDetection | None:
        """Observe a tool result and return a detection, if any.

        Records the action, checks for a state oscillation on mutated
        files, and tracks consecutive identical error signatures. A
        successful result resets the error run; a blocked call is
        never observed (the agent loop reports blocks itself).
        """
        self.record_action(name, args)
        oscillation = self._check_oscillation(name, args)
        if oscillation is not None:
            return oscillation
        signature = error_signature(result)
        if signature is None:
            self._error_run.clear()
            self._error_run_count = 0
            return None
        if self._error_run and self._error_run[-1] == signature:
            self._error_run_count += 1
        else:
            self._error_run = [signature]
            self._error_run_count = 1
        if self._error_run_count >= self.error_limit:
            first = signature
            self._error_run.clear()
            self._error_run_count = 0
            return LoopDetection(
                kind="error_signature",
                message=(
                    f"Same error {self.error_limit} times in a row: "
                    f"{signature!r}. The current approach is failing — "
                    "stop retrying it and try a completely different "
                    "approach."
                ),
                error_count=self.error_limit,
                first_result=first,
            )
        return None

    def _check_oscillation(
        self,
        name: str,
        args: Any,  # noqa: ANN401
    ) -> LoopDetection | None:
        """Return an oscillation detection for a just-executed mutation."""
        if name not in _MUTATING_TOOLS:
            return None
        target = _target_path(args)
        if target is None:
            return None
        before = self._pending_oscillation.pop(target, None)
        after = file_hash(target)
        previous = self._states.get(target)
        # A cycle returns the file to its *previous* state
        # (A -> B -> A); merely continuing from the last state
        # (A -> B -> C, where before == previous.after) is forward
        # progress, not oscillation. A no-op write (before == after)
        # is not a toggle either.
        if previous is not None and previous.before == after and before != after:
            self._states[target] = OscillationState(
                path=target,
                before=before,
                after=after,
            )
            return LoopDetection(
                kind="state_oscillation",
                message=(
                    f"File {target} returned to a previous state "
                    f"(hash {before or 'missing'} -> {after or 'missing'}): "
                    "you are toggling between two states. Stop "
                    "alternating and pick a different approach."
                ),
            )
        self._states[target] = OscillationState(
            path=target,
            before=before,
            after=after,
        )
        return None

    def reset(self) -> None:
        """Forget all history (used when the guard is reused)."""
        self._history.clear()
        self._error_run.clear()
        self._error_run_count = 0
        self._blocked.clear()
        self._states.clear()
        self._pending_oscillation.clear()


def prune_messages(
    messages: list[dict[str, Any]], keep: int = 1
) -> list[dict[str, Any]]:
    """Prune repetitive tool results from ``messages``, in place.

    Keeps the first ``keep`` tool-result messages, replaces later ones
    with a short marker naming how many were dropped, and returns the
    pruned messages. Assistant messages and everything else are left
    untouched. This is the context-pruning half of the recovery: it
    stops a loop from polluting the context with massive, repetitive
    error logs. ``keep`` below 1 is treated as 1.
    """
    keep = max(1, keep)
    tool_indexes = [
        index for index, message in enumerate(messages) if message.get("role") == "tool"
    ]
    if len(tool_indexes) <= keep:
        return messages
    for index in tool_indexes[keep:]:
        messages[index] = {
            "role": "tool",
            "tool_call_id": messages[index].get("tool_call_id"),
            "content": "[pruned: repeated tool result omitted]",
        }
    return messages
