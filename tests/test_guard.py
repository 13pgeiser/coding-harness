"""Tests for coding_harness.guard (loop detection and recovery)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from coding_harness.guard import (
    ACTION_SIMILARITY_THRESHOLD,
    ERROR_LIMIT,
    ESCALATION_LIMIT,
    HISTORY_LIMIT,
    REPEAT_LIMIT,
    LoopDetection,
    LoopGuard,
    OscillationState,
    _extract_error_lines,
    _path_arg,
    _similarity,
    _target_path,
    action_key,
    canonicalize_args,
    error_signature,
    file_hash,
    format_detection,
    normalise_text,
    prune_messages,
    state_fingerprint,
)

_ERR = "STDOUT:\n\nSTDERR:\nValueError: bad 42\n"
_OK = "STDOUT:\nhi\n\nSTDERR:\n"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _run(guard: LoopGuard, name: str, args: dict[str, Any], result: str = _OK) -> None:
    """Simulate one executed call: pre-check, then observe the result."""
    assert guard.check(name, args) is None
    guard.note_mutation(name, args)
    guard.observe_result(name, args, result)


# --- constants --------------------------------------------------------------


def test_threshold_constants() -> None:
    assert ACTION_SIMILARITY_THRESHOLD == 0.9
    assert REPEAT_LIMIT == 4
    assert ERROR_LIMIT == 4
    assert ESCALATION_LIMIT == 3
    assert HISTORY_LIMIT == 64


# --- normalise_text ---------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("  hello   world  ", "hello world"),
        ("at 0x1a2b3c and 0xDEAD", "at 0xADDR and 0xADDR"),
        ("on 2024-01-02T03:04:05Z done", "on <TS> done"),
        ("on 2024-01-02 done", "on <DATE> done"),
        ("count 3.14 and 42", "count <NUM> and <N>"),
        ("Traceback (most recent call last):", "TRACEBACK"),
        ('  File "x.py", line 42, in f\nValueError: bad', "ValueError: bad"),
        ("", ""),
    ],
)
def test_normalise_text(text: str, expected: str) -> None:
    assert normalise_text(text) == expected


def test_normalise_text_strips_ansi_codes() -> None:
    assert normalise_text("\x1b[31mred\x1b[0m") == "red"


def test_normalise_text_same_failure_different_line_numbers() -> None:
    assert normalise_text("ValueError: bad at line 42") == normalise_text(
        "ValueError: bad at line 99",
    )


# --- canonicalize_args / action_key -----------------------------------------


def test_canonicalize_args_sorts_keys_and_strips_values() -> None:
    assert canonicalize_args({"b": 1, "a": " x "}) == '{"a": "x", "b": 1}'
    assert canonicalize_args({"a": " x "}) == canonicalize_args({"a": "x"})


@pytest.mark.parametrize(
    "args",
    ["hello", 42, None, ["a", 1], {"a": object()}],
)
def test_canonicalize_args_non_dict_is_defensive(args: object) -> None:
    assert isinstance(canonicalize_args(args), str)


def test_action_key_includes_name_and_canonical_args() -> None:
    assert action_key("run_shell", {"command": " x "}) == 'run_shell:{"command": "x"}'
    assert action_key("run_shell", {"command": "x"}) != action_key(
        "read_file",
        {"command": "x"},
    )


def test_similarity_short_circuits() -> None:
    assert _similarity("a", "a") == 1.0
    assert _similarity("", "a") == 0.0
    assert _similarity("a", "") == 0.0
    assert 0.0 < _similarity("pytest", "ls -la") < 1.0


# --- error_signature --------------------------------------------------------


@pytest.mark.parametrize(
    "result",
    ["", "STDOUT:\nhi\n\nSTDERR:\n", "plain text", "ValueError: bad\n"],
)
def test_error_signature_none_for_non_failures(result: str) -> None:
    # A bare exception line without a traceback/STDERR is still a
    # failure for the last case only if it is a known exception.
    if result == "ValueError: bad\n":
        assert error_signature(result) == "ValueError: bad"
    else:
        assert error_signature(result) is None


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ("STDOUT:\n\nSTDERR:\nValueError: bad 42\n", "ValueError: bad <N>"),
        ("STDOUT:\n\nSTDERR:\nnope 9\n", "nope <N>"),
        ("STDERR:\nTypeError: oops 3\n", "TypeError: oops <N>"),
        ("Error executing run_shell: boom 7", "Error executing run_shell: boom <N>"),
        ("Unknown tool: nope", "Unknown tool: nope"),
        ("Error: something 1", "Error: something <N>"),
        ("ValueError: bad\n", "ValueError: bad"),
        ("  ValueError: bad  \n", "ValueError: bad"),
    ],
)
def test_error_signature_failures(result: str, expected: str) -> None:
    assert error_signature(result) == expected


def test_error_signature_ignores_unknown_exception_names() -> None:
    assert error_signature("WeirdError: bad\n") is None
    assert error_signature("STDERR:\nWeirdError: bad 1\n") == "WeirdError: bad <N>"


def test_extract_error_lines_only_known_exceptions() -> None:
    assert _extract_error_lines("ValueError: bad 1\nOtherError: x\n") == [
        "ValueError: bad <N>",
    ]
    assert _extract_error_lines("no exceptions here") == []
    assert _extract_error_lines("module.ValueError: bad 2") == [
        "module.ValueError: bad <N>",
    ]


def test_error_signature_normalises_line_numbers() -> None:
    assert error_signature("STDOUT:\n\nSTDERR:\nValueError: bad 42\n") == (
        error_signature("STDOUT:\n\nSTDERR:\nValueError: bad 99\n")
    )


# --- file_hash / path helpers -----------------------------------------------


def test_file_hash_roundtrip_and_missing(tmp_path: Path) -> None:
    path = tmp_path / "f.txt"
    path.write_text("hello", encoding="utf-8")
    assert file_hash(path) == _sha("hello")
    assert file_hash(str(path)) == _sha("hello")
    assert file_hash(tmp_path / "missing.txt") is None
    assert file_hash(tmp_path) is None  # a directory is not a file


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ({"path": "a.txt"}, "a.txt"),
        ({"file_path": "b.txt"}, "b.txt"),
        ({"filepath": "c.txt"}, "c.txt"),
        ({"filename": "d.txt"}, "d.txt"),
        ({"path": "  spaced.txt  "}, "spaced.txt"),
        ({"path": ""}, None),
        ({"path": 42}, None),
        ({}, None),
        ("not-a-dict", None),
    ],
)
def test_target_path(args: object, expected: str | None) -> None:
    assert _target_path(args) == expected


def test_path_arg_missing_sentinel() -> None:
    assert _path_arg({}) is not None
    assert _path_arg({"path": "x"}) == "x"
    assert _path_arg("nope") is not None  # sentinel, not None


def test_state_fingerprint() -> None:
    assert state_fingerprint(OscillationState("f", None, "abc")) == "f:->abc"
    assert state_fingerprint(OscillationState("f", "a", "b")) == "f:a->b"


# --- LoopDetection / format_detection ----------------------------------------


def test_loop_detection_is_blocked_only_for_identical_action() -> None:
    assert LoopDetection("identical_action", "m").is_blocked
    assert not LoopDetection("error_signature", "m").is_blocked
    assert not LoopDetection("state_oscillation", "m").is_blocked


def test_format_detection_returns_message() -> None:
    assert format_detection(LoopDetection("error_signature", "hello")) == "hello"


# --- identical-action detection ----------------------------------------------


def test_check_allows_first_three_identical_calls() -> None:
    guard = LoopGuard()
    for _ in range(3):
        _run(guard, "run_shell", {"command": "pytest"})
    assert guard.check("run_shell", {"command": "pytest"}) is not None


def test_check_blocks_fourth_identical_call() -> None:
    guard = LoopGuard()
    for _ in range(3):
        _run(guard, "run_shell", {"command": "pytest"})
    detection = guard.check("run_shell", {"command": "pytest"})
    assert detection is not None
    assert detection.kind == "identical_action"
    assert detection.is_blocked
    assert detection.blocked_count == 1
    assert detection.action_key == 'run_shell:{"command": "pytest"}'
    assert "Stop and try a completely different approach" in detection.message


def test_check_allows_reads_of_different_files() -> None:
    # Regression: the whole-JSON similarity of
    # ``read_file:{"path": "coding_harness/main.py"}`` vs ``.../tool.py``
    # is 0.91 (the shared prefix dominates), so distinct reads must not
    # count as a repeated action.
    guard = LoopGuard()
    for path in (
        "AGENTS.md",
        "TASK.md",
        "coding_harness/main.py",
        "coding_harness/tool.py",
        "coding_harness/guard.py",
        "coding_harness/ui.py",
    ):
        assert guard.check("read_file", {"path": path}) is None
        guard.observe_result("read_file", {"path": path}, _OK)


def test_check_blocks_fourth_identical_read() -> None:
    # Exact repeats of a read-only call still block on the 4th attempt.
    guard = LoopGuard()
    for _ in range(3):
        _run(guard, "read_file", {"path": "a.py"})
    assert guard.check("read_file", {"path": "a.py"}) is not None


def test_check_allows_different_ranges_of_same_file() -> None:
    guard = LoopGuard()
    for args in (
        {"path": "a.py"},
        {"path": "a.py", "start_line": 1, "end_line": 100},
        {"path": "a.py", "start_line": 101, "end_line": 200},
    ):
        assert guard.check("read_file", args) is None
        guard.observe_result("read_file", args, _OK)


def test_check_counts_only_consecutive_repeats() -> None:
    # Interleaving a different tool breaks the run.
    guard = LoopGuard()
    for name, args in (
        ("run_shell", {"command": "pytest"}),
        ("run_shell", {"command": "ls -la"}),
        ("run_shell", {"command": "pytest"}),
        ("run_shell", {"command": "ls -la"}),
        ("run_shell", {"command": "pytest"}),
    ):
        assert guard.check(name, args) is None
        guard.observe_result(name, args, _OK)


def test_check_different_tool_breaks_the_run() -> None:
    guard = LoopGuard()
    for _ in range(3):
        _run(guard, "run_shell", {"command": "pytest"})
    _run(guard, "read_file", {"path": "a.py"})
    assert guard.check("run_shell", {"command": "pytest"}) is None


def test_check_blocks_near_identical_calls() -> None:
    guard = LoopGuard()
    for command in (
        "pytest tests/test_a.py",
        "pytest tests/test_b.py",
        "pytest tests/test_c.py",
    ):
        _run(guard, "run_shell", {"command": command})
    assert guard.check("run_shell", {"command": "pytest tests/test_a.py"}) is not None


def test_check_allows_dissimilar_calls() -> None:
    guard = LoopGuard()
    for command in ("pytest", "ls -la", "pytest", "ls -la"):
        assert guard.check("run_shell", {"command": command}) is None
        guard.observe_result("run_shell", {"command": command}, _OK)


def test_check_blocks_then_escalates_after_limit() -> None:
    guard = LoopGuard()
    for _ in range(3):
        _run(guard, "run_shell", {"command": "pytest"})
    counts = []
    for _ in range(ESCALATION_LIMIT + 1):
        detection = guard.check("run_shell", {"command": "pytest"})
        counts.append(None if detection is None else detection.blocked_count)
    assert counts == [1, 2, 3, None]
    # After escalation the history is reset, so the next call runs.
    assert guard.check("run_shell", {"command": "pytest"}) is None


def test_blocked_calls_do_not_extend_the_run() -> None:
    guard = LoopGuard()
    for _ in range(3):
        _run(guard, "run_shell", {"command": "pytest"})
    # If blocked calls were recorded, the run would grow past 3 and
    # the attempt number in the message would climb; instead the
    # block count escalates 1, 2, 3 and then gives up.
    counts = []
    for _ in range(ESCALATION_LIMIT + 1):
        detection = guard.check("run_shell", {"command": "pytest"})
        counts.append(None if detection is None else detection.blocked_count)
    assert counts == [1, 2, 3, None]


def test_record_action_trims_history_to_limit() -> None:
    # With repeat_limit=2, a retained action blocks its repeat.
    # After HISTORY_LIMIT + 1 dissimilar actions the first one is
    # forgotten (history is bounded), while the newest is retained.
    # similarity_threshold=1.0 makes only exact key matches count,
    # isolating the history bound from near-duplicate similarity.
    commands = [f"cmd-{i}" for i in range(HISTORY_LIMIT + 1)]
    guard = LoopGuard(repeat_limit=2, similarity_threshold=1.0)
    for command in commands:
        guard.record_action("run_shell", {"command": command})
    assert guard.check("run_shell", {"command": commands[0]}) is None
    assert guard.check("run_shell", {"command": commands[-1]}) is not None


def test_custom_thresholds() -> None:
    guard = LoopGuard(repeat_limit=2, error_limit=2, similarity_threshold=0.5)
    _run(guard, "run_shell", {"command": "pytest"})
    assert guard.check("run_shell", {"command": "pytest"}) is not None


# --- error-signature detection -----------------------------------------------


def test_observe_result_detects_four_identical_errors() -> None:
    guard = LoopGuard()
    for _ in range(3):
        assert guard.observe_result("run_shell", {"command": "pytest"}, _ERR) is None
    detection = guard.observe_result("run_shell", {"command": "pytest"}, _ERR)
    assert detection is not None
    assert detection.kind == "error_signature"
    assert not detection.is_blocked
    assert detection.error_count == ERROR_LIMIT
    assert detection.first_result == "ValueError: bad <N>"
    assert "Same error 4 times in a row" in detection.message


def test_observe_result_resets_run_on_success() -> None:
    guard = LoopGuard()
    for _ in range(3):
        guard.observe_result("run_shell", {"command": "pytest"}, _ERR)
    assert guard.observe_result("run_shell", {"command": "pytest"}, _OK) is None
    assert guard.observe_result("run_shell", {"command": "pytest"}, _ERR) is None


def test_observe_result_resets_run_on_different_error() -> None:
    guard = LoopGuard()
    for _ in range(3):
        guard.observe_result("run_shell", {"command": "pytest"}, _ERR)
    assert (
        guard.observe_result(
            "run_shell",
            {"command": "pytest"},
            "STDOUT:\n\nSTDERR:\nTypeError: other 1\n",
        )
        is None
    )
    # The new run starts at one; three more of the same make four.
    for _ in range(2):
        assert (
            guard.observe_result(
                "run_shell",
                {"command": "pytest"},
                "STDOUT:\n\nSTDERR:\nTypeError: other 2\n",
            )
            is None
        )
    assert (
        guard.observe_result(
            "run_shell",
            {"command": "pytest"},
            "STDOUT:\n\nSTDERR:\nTypeError: other 3\n",
        )
        is not None
    )


def test_observe_result_error_run_resets_after_detection() -> None:
    guard = LoopGuard()
    for _ in range(ERROR_LIMIT):
        guard.observe_result("run_shell", {"command": "pytest"}, _ERR)
    assert guard.observe_result("run_shell", {"command": "pytest"}, _ERR) is None


# --- state oscillation --------------------------------------------------------


def test_oscillation_detected_on_a_b_a(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    path = Path("f.txt")
    path.write_text("A", encoding="utf-8")
    guard = LoopGuard()
    guard.note_mutation("write_file", {"path": "f.txt", "content": "B"})
    path.write_text("B", encoding="utf-8")
    assert (
        guard.observe_result("write_file", {"path": "f.txt", "content": "B"}, "Created")
        is None
    )
    guard.note_mutation("write_file", {"path": "f.txt", "content": "A"})
    path.write_text("A", encoding="utf-8")
    detection = guard.observe_result(
        "write_file",
        {"path": "f.txt", "content": "A"},
        "Overwrote",
    )
    assert detection is not None
    assert detection.kind == "state_oscillation"
    assert not detection.is_blocked
    assert "File f.txt returned to a previous state" in detection.message
    assert _sha("A") in detection.message
    assert _sha("B") in detection.message


def test_oscillation_not_triggered_by_forward_progress(tmp_path: Path) -> None:
    # A -> B -> C is forward progress, not a toggle.
    path = tmp_path / "f.txt"
    path.write_text("A", encoding="utf-8")
    guard = LoopGuard()
    guard.note_mutation("write_file", {"path": str(path), "content": "B"})
    path.write_text("B", encoding="utf-8")
    assert (
        guard.observe_result(
            "write_file",
            {"path": str(path), "content": "B"},
            "Created",
        )
        is None
    )
    guard.note_mutation("write_file", {"path": str(path), "content": "C"})
    path.write_text("C", encoding="utf-8")
    assert (
        guard.observe_result(
            "write_file",
            {"path": str(path), "content": "C"},
            "Created",
        )
        is None
    )


def test_note_mutation_ignores_non_mutating_and_bad_paths() -> None:
    guard = LoopGuard()
    guard.note_mutation("run_shell", {"command": "ls"})
    guard.note_mutation("write_file", {})
    guard.note_mutation("write_file", {"path": 42})
    guard.note_mutation("write_file", {"path": ""})
    # Nothing was recorded, so observing a mutation finds no pending
    # state and cannot report an oscillation.
    assert guard.observe_result("write_file", {"path": "f.txt"}, "x") is None


def test_oscillation_uses_alias_path_names(tmp_path: Path) -> None:
    path = tmp_path / "f.txt"
    path.write_text("A", encoding="utf-8")
    guard = LoopGuard()
    guard.note_mutation("edit_file", {"file_path": str(path), "old_text": "A"})
    path.write_text("B", encoding="utf-8")
    assert (
        guard.observe_result(
            "edit_file",
            {"file_path": str(path), "old_text": "A"},
            "Edited",
        )
        is None
    )


def test_oscillation_missing_file_is_a_state(tmp_path: Path) -> None:
    path = tmp_path / "f.txt"
    guard = LoopGuard()
    # First mutation creates the file (before=None).
    guard.note_mutation("write_file", {"path": str(path), "content": "A"})
    path.write_text("A", encoding="utf-8")
    assert (
        guard.observe_result(
            "write_file",
            {"path": str(path), "content": "A"},
            "Created",
        )
        is None
    )
    # Deleting it returns to the "missing" state -> oscillation.
    guard.note_mutation("write_file", {"path": str(path), "content": ""})
    path.unlink()
    detection = guard.observe_result(
        "write_file",
        {"path": str(path), "content": ""},
        "Overwrote",
    )
    assert detection is not None
    assert "missing" in detection.message
    assert detection.message.startswith(f"File {path} returned to a previous state")


def test_check_oscillation_without_path() -> None:
    guard = LoopGuard()
    assert guard.observe_result("write_file", {"content": "A"}, "x") is None
    assert guard.observe_result("edit_file", {"path": 42}, "x") is None


def test_check_oscillation_without_pending_state(tmp_path: Path) -> None:
    path = tmp_path / "f.txt"
    path.write_text("A", encoding="utf-8")
    guard = LoopGuard()
    # No note_mutation: before is unknown, so no oscillation can fire.
    assert (
        guard.observe_result("write_file", {"path": str(path), "content": "A"}, "x")
        is None
    )


def test_reset_clears_all_state() -> None:
    guard = LoopGuard()
    for _ in range(3):
        _run(guard, "run_shell", {"command": "pytest"})
    assert guard.check("run_shell", {"command": "pytest"}) is not None
    guard.reset()
    # A fresh guard runs the same call, and three fresh repetitions
    # are again needed before a block.
    assert guard.check("run_shell", {"command": "pytest"}) is None
    for _ in range(3):
        _run(guard, "run_shell", {"command": "pytest"})
    assert guard.check("run_shell", {"command": "pytest"}) is not None


# --- prune_messages -----------------------------------------------------------


def _messages() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": ""},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "working"},
        {"role": "tool", "tool_call_id": "1", "content": "first"},
        {"role": "assistant", "content": "again"},
        {"role": "tool", "tool_call_id": "2", "content": "second"},
        {"role": "tool", "tool_call_id": "3", "content": "third"},
    ]


def test_prune_messages_keeps_first_and_replaces_rest() -> None:
    messages = _messages()
    result = prune_messages(messages, keep=1)
    assert result is messages
    assert messages[3]["content"] == "first"
    assert messages[5]["content"] == "[pruned: repeated tool result omitted]"
    assert messages[5]["tool_call_id"] == "2"
    assert messages[6]["content"] == "[pruned: repeated tool result omitted]"
    # Non-tool messages are untouched.
    assert messages[2] == {"role": "assistant", "content": "working"}
    assert messages[4] == {"role": "assistant", "content": "again"}


def test_prune_messages_keep_two() -> None:
    messages = _messages()
    prune_messages(messages, keep=2)
    assert messages[5]["content"] == "second"
    assert messages[6]["content"] == "[pruned: repeated tool result omitted]"


def test_prune_messages_keep_below_one_is_one() -> None:
    messages = _messages()
    prune_messages(messages, keep=0)
    assert messages[3]["content"] == "first"
    assert messages[5]["content"] == "[pruned: repeated tool result omitted]"


@pytest.mark.parametrize("keep", [3, 10])
def test_prune_messages_noop_when_within_keep(keep: int) -> None:
    messages = _messages()
    assert prune_messages(messages, keep=keep) is messages
    assert messages[6]["content"] == "third"


def test_prune_messages_no_tool_messages() -> None:
    messages: list[dict[str, Any]] = [{"role": "user", "content": "hi"}]
    assert prune_messages(messages) is messages
    assert messages == [{"role": "user", "content": "hi"}]
