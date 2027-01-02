"""Tests for coding_harness.tool (run_shell, read_file, write_file, edit_file)."""

from __future__ import annotations

import hashlib
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from coding_harness import dispatch as dispatch_module
from coding_harness import files as files_module
from coding_harness import shell as shell_module
from coding_harness import tokens as tokens_module
from coding_harness.tool import (
    MAX_READ_LINES,
    MAX_TOOL_TOKENS,
    SHELL_TIMEOUT_SECONDS,
    ToolError,
    count_tokens,
    edit_file,
    execute_tool,
    is_truncated_output,
    read_file,
    run_shell,
    tool_names,
    tools,
    truncate_tool_output,
    write_file,
)


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _schema(tool_name: str) -> dict[str, Any]:
    for entry in tools:
        tool = cast("dict[str, Any]", entry)
        if tool["function"]["name"] == tool_name:
            return tool
    pytest.fail(f"tool not advertised: {tool_name}")


# --- advertisement ---------------------------------------------------------


def test_tool_names_match_advertised_tools() -> None:
    assert tool_names() == ["run_shell", "read_file", "write_file", "edit_file"]
    assert [cast("dict[str, Any]", t)["function"]["name"] for t in tools] == (
        tool_names()
    )


def test_read_file_schema() -> None:
    tool = _schema("read_file")
    assert tool["type"] == "function"
    params = tool["function"]["parameters"]
    assert params["required"] == ["path"]
    assert set(params["properties"]) == {"path", "start_line", "end_line"}
    assert params["properties"]["start_line"]["type"] == "integer"
    assert params["properties"]["end_line"]["type"] == "integer"


def test_write_file_schema() -> None:
    assert _schema("write_file")["function"]["parameters"]["required"] == [
        "path",
        "content",
    ]


def test_edit_file_schema() -> None:
    params = _schema("edit_file")["function"]["parameters"]
    assert params["required"] == ["path", "old_text", "new_text"]
    assert params["properties"]["replace_all"]["type"] == "boolean"
    assert params["properties"]["replace_all"]["default"] is False


# --- run_shell -------------------------------------------------------------


def test_run_shell_stdout_and_stderr() -> None:
    assert run_shell("printf 'out\\n'; printf 'err\\n' >&2") == (
        "exit code: 0\nSTDOUT:\nout\n\nSTDERR:\nerr\n"
    )


def test_run_shell_includes_nonzero_exit_code() -> None:
    assert run_shell("printf 'err\\n' >&2; exit 3") == (
        "exit code: 3\nSTDOUT:\n\nSTDERR:\nerr\n"
    )


@pytest.mark.parametrize("command", ["", "   ", 42, None])
def test_run_shell_rejects_bad_command(command: object) -> None:
    with pytest.raises(ToolError, match="command"):
        run_shell(cast("str", command))


@pytest.mark.parametrize("exc", [OSError("boom"), subprocess.SubprocessError("boom")])
def test_run_shell_reports_spawn_errors(
    monkeypatch: pytest.MonkeyPatch,
    exc: BaseException,
) -> None:
    seen: dict[str, Any] = {}

    def fake_popen(*_args: object, **kwargs: object) -> object:
        seen.update(kwargs)
        raise exc

    monkeypatch.setattr(shell_module.subprocess, "Popen", fake_popen)
    with pytest.raises(ToolError, match="Failed to execute command"):
        run_shell("sleep 999")
    assert seen["shell"] is True
    assert seen["start_new_session"] is True
    assert seen["text"] is True
    assert seen["stdout"] is shell_module.subprocess.PIPE
    assert seen["stderr"] is shell_module.subprocess.PIPE


def test_run_shell_timeout_kills_process_group_and_keeps_partial_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    killed: list[tuple[int, int]] = []

    class FakeProc:
        pid = 4242
        returncode: int | None = -9
        stdout = None
        stderr = None

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            if timeout == 240:
                raise subprocess.TimeoutExpired("sleep", 240)
            return "partial out\n", "partial err\n"

        def wait(self, timeout: float | None = None) -> int:  # noqa: ARG002
            return -9

    def fake_popen(*_args: object, **_kwargs: object) -> FakeProc:
        return FakeProc()

    def fake_killpg(pgid: int, sig: int) -> None:
        killed.append((pgid, sig))

    monkeypatch.setattr(shell_module.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(shell_module.os, "killpg", fake_killpg)
    result = run_shell("sleep 999")
    assert killed == [(4242, shell_module.signal.SIGKILL)]
    assert "TIMEOUT after 240s" in result
    assert "partial out" in result
    assert "partial err" in result
    assert "exit code: -9" in result


def test_run_shell_timeout_is_bounded_and_reports_partial_output() -> None:
    start = time.monotonic()
    result = run_shell("echo before; sleep 30", timeout=1)
    assert time.monotonic() - start < 5
    assert "TIMEOUT after 1s" in result
    assert "before" in result


def test_run_shell_timeout_kills_background_children(tmp_path: Path) -> None:
    marker = tmp_path / "dangled"
    result = run_shell(
        f"(sleep 3; echo DANGLED > {marker}) & echo started; sleep 30",
        timeout=1,
    )
    assert "TIMEOUT" in result
    assert "started" in result
    time.sleep(4)
    assert not marker.exists()


def test_run_shell_zero_timeout_disables_deadline() -> None:
    assert run_shell("echo ok", timeout=0) == "exit code: 0\nSTDOUT:\nok\n\nSTDERR:\n"


def test_run_shell_timeout_closes_blocked_pipes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[str] = []

    class _Stream:
        def __init__(self, name: str) -> None:
            self._name = name

        def close(self) -> None:
            closed.append(self._name)

    class _BlockedProc:
        pid = 5150
        returncode: int | None = -9
        stdout = _Stream("stdout")
        stderr = None

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            raise subprocess.TimeoutExpired("sleep", timeout or 0)

        def wait(self, timeout: float | None = None) -> int:  # noqa: ARG002
            return -9

    monkeypatch.setattr(
        shell_module.subprocess, "Popen", lambda *_a, **_k: _BlockedProc()
    )
    monkeypatch.setattr(shell_module.os, "killpg", lambda _pgid, _sig: None)
    result = run_shell("sleep 999", timeout=1)
    assert closed == ["stdout"]
    assert "TIMEOUT after 1s" in result
    assert "STDOUT:\n" in result


def test_run_shell_timeout_without_exit_code(monkeypatch: pytest.MonkeyPatch) -> None:
    class _UnknownProc:
        pid = 5151
        returncode: int | None = None
        stdout = None
        stderr = None

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            if timeout == 1:
                raise subprocess.TimeoutExpired("sleep", 1)
            return "", ""

        def wait(self, timeout: float | None = None) -> int:  # noqa: ARG002
            return 0

    monkeypatch.setattr(
        shell_module.subprocess, "Popen", lambda *_a, **_k: _UnknownProc()
    )
    monkeypatch.setattr(shell_module.os, "killpg", lambda _pgid, _sig: None)
    result = run_shell("sleep 999", timeout=1)
    assert "TIMEOUT after 1s" in result
    assert "exit code:" not in result


def test_run_shell_communicate_error_kills_group_and_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    killed: list[tuple[int, int]] = []

    class _BrokenProc:
        pid = 5152
        returncode: int | None = None
        stdout = None
        stderr = None

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:  # noqa: ARG002
            raise OSError("pipe broke")

    monkeypatch.setattr(
        shell_module.subprocess, "Popen", lambda *_a, **_k: _BrokenProc()
    )
    monkeypatch.setattr(
        shell_module.os,
        "killpg",
        lambda pgid, sig: killed.append((pgid, sig)),
    )
    with pytest.raises(ToolError, match="Failed to execute command"):
        run_shell("sleep 999")
    assert killed == [(5152, shell_module.signal.SIGKILL)]


def test_kill_process_group_tolerates_raced_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def gone(_pgid: int, _sig: int) -> None:
        raise ProcessLookupError("already gone")

    monkeypatch.setattr(shell_module.os, "killpg", gone)
    proc = cast("Any", SimpleNamespace(pid=9999))
    shell_module._kill_process_group(proc)  # noqa: SLF001 -- must not raise


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ({}, None),
        ({"timeout": True}, None),
        ({"timeout": 0}, None),
        ({"timeout": -5}, None),
        ({"timeout": 30}, 30.0),
        ({"timeout": 2.5}, 2.5),
        ({"timeout": "10"}, 10.0),
        ({"timeout": "0"}, None),
        ({"timeout": "-1"}, None),
        ({"timeout": "soon"}, None),
        ({"timeout": None}, None),
        ({"timeout": [1]}, None),
    ],
)
def test_tool_timeout_seconds(args: dict[str, Any], expected: float | None) -> None:
    assert dispatch_module._tool_timeout_seconds(args) == expected  # noqa: SLF001


# --- read_file -------------------------------------------------------------


def test_read_file_whole_file_with_line_numbers(tmp_path: Path) -> None:
    path = _write(tmp_path, "a.txt", "one\ntwo\nthree\n")
    assert read_file(str(path)) == "1: one\n2: two\n3: three"


def test_read_file_preserves_blank_lines(tmp_path: Path) -> None:
    path = _write(tmp_path, "a.txt", "a\n\nb\n")
    assert read_file(str(path)) == "1: a\n2: \n3: b"


def test_read_file_range_is_inclusive(tmp_path: Path) -> None:
    path = _write(tmp_path, "a.txt", "one\ntwo\nthree\nfour\n")
    assert read_file(str(path), 2, 3) == "2: two\n3: three"


def test_read_file_start_only_and_end_only(tmp_path: Path) -> None:
    path = _write(tmp_path, "a.txt", "one\ntwo\nthree\n")
    assert read_file(str(path), start_line=2) == "2: two\n3: three"
    assert read_file(str(path), end_line=2) == "1: one\n2: two"


def test_read_file_accepts_integer_strings(tmp_path: Path) -> None:
    path = _write(tmp_path, "a.txt", "one\ntwo\nthree\n")
    assert read_file(str(path), " 2 ", "3") == "2: two\n3: three"


def test_read_file_end_beyond_eof_is_clamped(tmp_path: Path) -> None:
    path = _write(tmp_path, "a.txt", "one\ntwo\n")
    assert read_file(str(path), 1, 99) == "1: one\n2: two"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"start_line": 3, "end_line": 2}, "must not be before"),
        ({"start_line": 0}, "at least 1"),
        ({"start_line": -1}, "at least 1"),
        ({"end_line": 0}, "at least 1"),
        ({"start_line": True}, "must be an integer"),
        ({"start_line": 1.5}, "must be an integer"),
        ({"start_line": "two"}, "must be an integer"),
        ({"start_line": ""}, "must be an integer"),
        ({"start_line": None, "end_line": "1.5"}, "must be an integer"),
    ],
)
def test_read_file_rejects_bad_ranges(
    tmp_path: Path,
    kwargs: dict[str, Any],
    match: str,
) -> None:
    path = _write(tmp_path, "a.txt", "one\ntwo\n")
    with pytest.raises(ToolError, match=match):
        read_file(str(path), **kwargs)


def test_read_file_start_beyond_eof(tmp_path: Path) -> None:
    path = _write(tmp_path, "a.txt", "one\ntwo\n")
    with pytest.raises(ToolError, match=r"beyond end of file.*has 2 line"):
        read_file(str(path), start_line=3)


def test_read_file_empty_file(tmp_path: Path) -> None:
    path = _write(tmp_path, "empty.txt", "")
    assert read_file(str(path)) == "File is empty (0 lines)."
    with pytest.raises(ToolError, match=r"beyond end of file.*empty"):
        read_file(str(path), start_line=2)


def test_read_file_max_lines(tmp_path: Path) -> None:
    path = tmp_path / "big.txt"
    path.write_text(
        "".join(f"line {i}\n" for i in range(1, MAX_READ_LINES + 2)),
        encoding="utf-8",
    )
    assert len(read_file(str(path), 1, MAX_READ_LINES).splitlines()) == MAX_READ_LINES
    with pytest.raises(ToolError, match="exceeds the maximum"):
        read_file(str(path))
    assert read_file(str(path), 2, MAX_READ_LINES + 1) == "\n".join(
        f"{n}: line {n}" for n in range(2, MAX_READ_LINES + 2)
    )


@pytest.mark.parametrize(
    "bad_path",
    [42, None, "", "   ", "a\x00b"],
)
def test_read_file_rejects_bad_path(bad_path: object) -> None:
    with pytest.raises(ToolError, match="path"):
        read_file(cast("str", bad_path))


def test_read_file_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="File not found"):
        read_file(str(tmp_path / "nope.txt"))


def test_read_file_directory(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="directory"):
        read_file(str(tmp_path))


def test_read_file_not_regular_file(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    with pytest.raises(ToolError, match="not a regular file"):
        read_file(str(fifo))


def test_read_file_invalid_utf8(tmp_path: Path) -> None:
    path = tmp_path / "bin.dat"
    path.write_bytes(b"\xff\xfe not text")
    with pytest.raises(ToolError, match="not valid UTF-8"):
        read_file(str(path))


def test_read_file_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(tmp_path, "a.txt", "secret\n")

    def fake_open(self: Path, *_args: object, **_kwargs: object) -> object:  # noqa: ARG001
        raise PermissionError("denied")

    monkeypatch.setattr(files_module.Path, "open", fake_open)
    with pytest.raises(ToolError, match="Cannot read file"):
        read_file(str(path))


# --- write_file ------------------------------------------------------------


def test_write_file_creates_new_file(tmp_path: Path) -> None:
    path = tmp_path / "new.txt"
    assert write_file(str(path), "hello\n") == f"Created {path} (6 characters)."
    assert path.read_text(encoding="utf-8") == "hello\n"
    assert not list(tmp_path.glob(".*.tmp"))


def test_write_file_overwrites_and_preserves_mode(tmp_path: Path) -> None:
    path = _write(tmp_path, "script.sh", "old\n")
    path.chmod(0o755)
    assert write_file(str(path), "new\n") == f"Overwrote {path} (4 characters)."
    assert path.read_text(encoding="utf-8") == "new\n"
    assert path.stat().st_mode & 0o777 == 0o755


def test_write_file_creates_parent_directories(tmp_path: Path) -> None:
    path = tmp_path / "a" / "b" / "deep.txt"
    write_file(str(path), "deep")
    assert path.read_text(encoding="utf-8") == "deep"


def test_write_file_empty_and_whitespace_content(tmp_path: Path) -> None:
    empty = tmp_path / "empty.txt"
    assert write_file(str(empty), "") == f"Created {empty} (0 characters)."
    assert empty.read_text(encoding="utf-8") == ""
    ws = tmp_path / "ws.txt"
    write_file(str(ws), "   \n")
    assert ws.read_text(encoding="utf-8") == "   \n"


@pytest.mark.parametrize(
    ("path", "content"),
    [
        ("", "x"),
        ("   ", "x"),
        ("a\x00b", "x"),
        (42, "x"),
        ("ok.txt", 42),
        ("ok.txt", None),
    ],
)
def test_write_file_rejects_bad_arguments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: object,
    content: object,
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ToolError):
        write_file(cast("str", path), cast("str", content))


def test_write_file_directory(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="directory"):
        write_file(str(tmp_path), "x")


def test_write_file_parent_is_a_file(tmp_path: Path) -> None:
    blocker = _write(tmp_path, "blocker", "not a directory")
    with pytest.raises(ToolError, match="Cannot create parent directory"):
        write_file(str(blocker / "child.txt"), "x")


def test_write_file_replace_failure_keeps_original(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _write(tmp_path, "a.txt", "original\n")

    def failing_replace(self: Path, *_args: object, **_kwargs: object) -> object:  # noqa: ARG001
        raise OSError("replace failed")

    monkeypatch.setattr(files_module.Path, "replace", failing_replace)
    with pytest.raises(ToolError, match="Cannot write file"):
        write_file(str(path), "replacement\n")
    assert path.read_text(encoding="utf-8") == "original\n"
    assert not list(tmp_path.glob(".*.tmp"))


def test_write_file_temp_creation_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing_temp(*_args: object, **_kwargs: object) -> object:
        raise OSError("no temp")

    monkeypatch.setattr(files_module.tempfile, "NamedTemporaryFile", failing_temp)
    with pytest.raises(ToolError, match="Cannot write file"):
        write_file(str(tmp_path / "a.txt"), "x")


def test_write_file_chmod_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _write(tmp_path, "a.txt", "old\n")

    def failing_chmod(self: Path, *_args: object, **_kwargs: object) -> object:  # noqa: ARG001
        raise OSError("chmod failed")

    monkeypatch.setattr(files_module.Path, "chmod", failing_chmod)
    with pytest.raises(ToolError, match="Cannot write file"):
        write_file(str(path), "new\n")
    assert path.read_text(encoding="utf-8") == "old\n"
    assert not list(tmp_path.glob(".*.tmp"))


def test_write_file_unencodable_content(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="Cannot write file"):
        write_file(str(tmp_path / "a.txt"), "\ud800")
    assert not (tmp_path / "a.txt").exists()


# --- edit_file -------------------------------------------------------------


def test_edit_file_replaces_unique_occurrence(tmp_path: Path) -> None:
    path = _write(tmp_path, "a.txt", "hello world\nsecond line\n")
    assert edit_file(str(path), "world", "there") == (
        f"Edited {path}: replaced 1 occurrence."
    )
    assert path.read_text(encoding="utf-8") == "hello there\nsecond line\n"


def test_edit_file_replace_all(tmp_path: Path) -> None:
    path = _write(tmp_path, "a.txt", "foo foo foo\n")
    assert edit_file(str(path), "foo", "bar", replace_all=True) == (
        f"Edited {path}: replaced 3 occurrences."
    )
    assert path.read_text(encoding="utf-8") == "bar bar bar\n"


def test_edit_file_replace_all_with_single_occurrence(tmp_path: Path) -> None:
    path = _write(tmp_path, "a.txt", "only once\n")
    edit_file(str(path), "once", "twice", replace_all=True)
    assert path.read_text(encoding="utf-8") == "only twice\n"


def test_edit_file_can_delete_with_empty_new_text(tmp_path: Path) -> None:
    path = _write(tmp_path, "a.txt", "keep\nremove\nkeep\n")
    edit_file(str(path), "remove\n", "")
    assert path.read_text(encoding="utf-8") == "keep\nkeep\n"


def test_edit_file_preserves_crlf(tmp_path: Path) -> None:
    path = tmp_path / "crlf.txt"
    path.write_bytes(b"first\r\nsecond\r\n")
    edit_file(str(path), "second", "2nd")
    assert path.read_bytes() == b"first\r\n2nd\r\n"


@pytest.mark.parametrize(
    ("old", "new", "replace_all", "match"),
    [
        ("", "x", False, "old_text.*must not be empty"),
        ("x", "x", False, "identical"),
        ("x", "y", "yes", "replace_all.*boolean"),
        ("x", "y", 1, "replace_all.*boolean"),
        ("x", 42, False, "new_text.*string"),
    ],
)
def test_edit_file_rejects_bad_arguments(
    tmp_path: Path,
    old: object,
    new: object,
    replace_all: object,
    match: str,
) -> None:
    path = _write(tmp_path, "a.txt", "x\n")
    with pytest.raises(ToolError, match=match):
        edit_file(
            str(path),
            cast("str", old),
            cast("str", new),
            replace_all=cast("bool", replace_all),
        )


def test_edit_file_not_found(tmp_path: Path) -> None:
    path = _write(tmp_path, "a.txt", "hello\n")
    with pytest.raises(ToolError, match="not found"):
        edit_file(str(path), "goodbye", "hi")


def test_edit_file_ambiguous_without_replace_all(tmp_path: Path) -> None:
    path = _write(tmp_path, "a.txt", "same\nsame\n")
    with pytest.raises(ToolError, match=r"occurs 2 times.*replace_all"):
        edit_file(str(path), "same", "changed")


def test_edit_file_missing_file_and_directory(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="File not found"):
        edit_file(str(tmp_path / "nope.txt"), "x", "y")
    with pytest.raises(ToolError, match="directory"):
        edit_file(str(tmp_path), "x", "y")


# --- execute_tool dispatch -------------------------------------------------


def test_execute_tool_unknown_tool() -> None:
    assert execute_tool("nope", {}) == "Unknown tool: nope"


def test_execute_tool_non_dict_args() -> None:
    assert execute_tool("read_file", cast("dict[str, Any]", "oops")) == (
        "Error executing read_file: arguments must be an object (dict), got str."
    )


def test_execute_tool_run_shell() -> None:
    assert execute_tool("run_shell", {"command": "echo hello"}) == (
        "exit code: 0\nSTDOUT:\nhello\n\nSTDERR:\n"
    )
    assert execute_tool("run_shell", {}).startswith("Error executing run_shell: ")
    assert execute_tool("run_shell", {"command": 42}).startswith(
        "Error executing run_shell: ",
    )
    assert execute_tool("run_shell", {"command": ""}).startswith(
        "Error executing run_shell: ",
    )


def test_execute_tool_run_shell_timeout_override() -> None:
    result = execute_tool(
        "run_shell",
        {"command": "echo before; sleep 30", "timeout": 1},
    )
    assert "TIMEOUT after 1s" in result
    assert "before" in result


def test_execute_tool_reports_subprocess_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_popen(*_args: object, **_kwargs: object) -> object:
        raise OSError("boom")

    monkeypatch.setattr(shell_module.subprocess, "Popen", fake_popen)
    assert execute_tool("run_shell", {"command": "sleep 999"}).startswith(
        "Error executing run_shell: ",
    )


def test_execute_tool_reports_unexpected_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(_args: dict[str, Any]) -> str:
        raise RuntimeError("surprise")

    monkeypatch.setitem(dispatch_module._HANDLERS, "read_file", boom)  # noqa: SLF001
    assert execute_tool("read_file", {"path": "x"}) == (
        "Error executing read_file: surprise"
    )


def test_execute_tool_read_file(tmp_path: Path) -> None:
    path = _write(tmp_path, "a.txt", "one\ntwo\nthree\n")
    assert execute_tool("read_file", {"path": str(path)}) == (
        "1: one\n2: two\n3: three"
    )
    assert (
        execute_tool(
            "read_file",
            {"file_path": str(path), "start_line": 2, "end_line": 2},
        )
        == "2: two"
    )
    assert (
        execute_tool(
            "read_file",
            {"filepath": str(path), "start": 2, "end": 3},
        )
        == "2: two\n3: three"
    )
    assert (
        execute_tool(
            "read_file",
            {"filename": str(path), "offset": 3, "stop_line": 3},
        )
        == "3: three"
    )
    assert (
        execute_tool(
            "read_file",
            {"path": str(path), "limit": 2},
        )
        == "1: one\n2: two"
    )
    assert (
        execute_tool(
            "read_file",
            {"path": str(path), "start_line": 2, "limit": 2},
        )
        == "2: two\n3: three"
    )
    assert execute_tool("read_file", {"path": str(path), "limit": 0}).startswith(
        "Error executing read_file: ",
    )
    assert execute_tool(
        "read_file",
        {"path": str(path), "end_line": 2, "limit": 1},
    ) == (
        "Error executing read_file: Pass either 'end_line' or 'limit' "
        "for read_file, not both."
    )
    assert execute_tool("read_file", {}).startswith(
        "Error executing read_file: Missing required argument",
    )
    assert execute_tool("read_file", {"path": str(tmp_path / "nope")}).startswith(
        "Error executing read_file: File not found",
    )


def test_execute_tool_write_file(tmp_path: Path) -> None:
    path = tmp_path / "out.txt"
    assert execute_tool("write_file", {"path": str(path), "content": "hi"}) == (
        f"Created {path} (2 characters)."
    )
    assert execute_tool("write_file", {"file_path": str(path), "text": "yo"}) == (
        f"Overwrote {path} (2 characters)."
    )
    assert path.read_text(encoding="utf-8") == "yo"
    other = tmp_path / "other.txt"
    assert execute_tool("write_file", {"filepath": str(other), "data": "d"}) == (
        f"Created {other} (1 characters)."
    )
    assert execute_tool("write_file", {"path": str(path)}).startswith(
        "Error executing write_file: Missing required argument",
    )
    assert execute_tool("write_file", {"content": "x"}).startswith(
        "Error executing write_file: Missing required argument",
    )


def test_execute_tool_edit_file(tmp_path: Path) -> None:
    path = _write(tmp_path, "a.txt", "foo foo\n")
    assert (
        execute_tool(
            "edit_file",
            {"path": str(path), "old_str": "foo", "new_str": "bar", "all": True},
        )
        == f"Edited {path}: replaced 2 occurrences."
    )
    assert path.read_text(encoding="utf-8") == "bar bar\n"
    assert execute_tool(
        "edit_file",
        {"path": str(path), "search": "bar", "replacement": "baz", "replace_all": True},
    ).startswith("Edited")
    assert execute_tool(
        "edit_file",
        {
            "path": str(path),
            "find": "baz",
            "replace": "qux",
            "replace_everywhere": True,
        },
    ).startswith("Edited")
    # No replace_all given: ambiguous edits must fail.
    _write(tmp_path, "a.txt", "same same\n")
    assert execute_tool(
        "edit_file",
        {"path": str(path), "old_text": "same", "new_text": "x"},
    ).startswith("Error executing edit_file: old_text occurs 2 times")
    assert execute_tool(
        "edit_file",
        {"path": str(path), "old_text": "same"},
    ).startswith("Error executing edit_file: Missing required argument")
    assert execute_tool(
        "edit_file",
        {"old_text": "same", "new_text": "x"},
    ).startswith("Error executing edit_file: Missing required argument")


# --- token cap --------------------------------------------------------------


def test_shell_timeout_constant() -> None:
    assert SHELL_TIMEOUT_SECONDS == 240
    assert MAX_TOOL_TOKENS == 16384


def test_count_tokens() -> None:
    assert count_tokens("") == 0
    assert count_tokens("hello world") > 0
    assert count_tokens("word " * 100) >= 100


def test_count_tokens_special_tokens_are_ordinary_text() -> None:
    """Regression: special-token literals must not raise or collapse.

    tiktoken's ``encode`` raises ``ValueError`` on the exact
    special-token spellings (e.g. ``< |endoftext|>``), and
    ``allowed_special="all"`` collapses each to a single token. Tool
    output is data, so each literal must be counted as ordinary BPE
    text — 7 tokens for ``< |endoftext|>``, not 1 or an exception.
    """
    for token in (
        "< |endoftext|>",
        "< |endofprompt|>",
        "< |fim_prefix|>",
        "< |fim_middle|>",
        "< |fim_suffix|>",
    ):
        assert count_tokens(token) == 7
        assert count_tokens(f"hello {token} world") == 9
        assert count_tokens(f"{token} {token}") == 14


class _BrokenEncoder:
    """Encoder fake whose ``encode`` always fails (like a bad BPE table)."""

    def encode(self, _text: str, **_kwargs: Any) -> list[int]:  # noqa: ANN401
        raise ValueError("boom")


def _broken_encoder() -> _BrokenEncoder:
    return _BrokenEncoder()


def test_count_tokens_encode_failure_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A broken encoder degrades to the char estimate, never raises."""
    monkeypatch.setattr(tokens_module, "_get_encoder", _broken_encoder)
    assert count_tokens("abcd") == 1
    assert count_tokens("hello world") == 2  # len("hello world") // 4


def test_truncate_tool_output_with_special_tokens() -> None:
    """Truncating output containing special tokens must not raise."""
    text = "< |endoftext|> " * 20
    truncated = truncate_tool_output(text, max_tokens=5)
    assert truncated.startswith("< |endoftext")
    assert "[output truncated" in truncated
    assert "tokens (limit: 5 tokens)" in truncated
    # Within budget the text is returned unchanged, not re-encoded.
    assert truncate_tool_output("< |endoftext|>") == "< |endoftext|>"
    # Truncation stays idempotent.
    assert truncate_tool_output(truncated, max_tokens=5) == truncated


def test_truncate_tool_output_encode_failure_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A broken encoder falls back to character-based truncation."""
    monkeypatch.setattr(tokens_module, "_get_encoder", _broken_encoder)
    truncated = truncate_tool_output("abcdefghij" * 100, max_tokens=10)
    assert truncated.startswith("abcdefghij")
    assert "[output truncated" in truncated


def test_execute_tool_does_not_raise_on_special_tokens() -> None:
    """Regression for the crash in failure.log: ``run_shell`` output
    containing ``< |endoftext|>`` used to propagate a ``ValueError``
    out of ``execute_tool`` (via ``truncate_tool_output``)."""
    result = execute_tool("run_shell", {"command": "printf '< |endoftext|>\\n'"})
    assert "< |endoftext|>" in result
    assert not result.startswith("Error executing")


def test_execute_tool_truncates_special_token_flood(tmp_path: Path) -> None:
    """Over-budget output made only of special tokens is truncated."""
    path = tmp_path / "specials.txt"
    path.write_text("< |endoftext|> " * 3000, encoding="utf-8")
    result = execute_tool("read_file", {"path": str(path)})
    assert is_truncated_output(result)
    assert "[output truncated" in result


def test_get_encoder_failure_degrades_to_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tokens_module, "_ENCODER_CACHE", tokens_module._ENCODER_UNSET)  # noqa: SLF001

    def _boom(_name: str) -> object:
        raise RuntimeError("no network")

    monkeypatch.setattr(tokens_module.tiktoken, "get_encoding", _boom)
    assert tokens_module._get_encoder() is None  # noqa: SLF001
    # The failure is cached: a second call must not re-fetch.
    assert tokens_module._get_encoder() is None  # noqa: SLF001
    assert count_tokens("hello world") == 2  # len("hello world") // 4


# --- bundled encoding (PyInstaller) -----------------------------------------


def _cache_key() -> str:
    return hashlib.sha1(tokens_module._ENCODING_URL.encode()).hexdigest()  # noqa: SLF001, S324


def _write_bundled(tmp_path: Path, data: bytes) -> Path:
    """Write a fake bundled encoding file next to the module."""
    bundled = tmp_path / "cl100k_base.tiktoken"
    bundled.write_bytes(data)
    return bundled


def test_bundled_encoding_path_prefers_meipass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    meipass_file = tmp_path / "coding_harness" / "cl100k_base.tiktoken"
    meipass_file.parent.mkdir(parents=True)
    meipass_file.write_bytes(b"x")
    monkeypatch.setattr(tokens_module.sys, "_MEIPASS", str(tmp_path), raising=False)
    assert tokens_module._bundled_encoding_path() == meipass_file  # noqa: SLF001


def test_bundled_encoding_path_falls_back_to_module_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module_file = tmp_path / "cl100k_base.tiktoken"
    module_file.write_bytes(b"x")
    monkeypatch.setattr(tokens_module.sys, "_MEIPASS", str(tmp_path), raising=False)
    monkeypatch.setattr(tokens_module, "__file__", str(tmp_path / "tool.py"))
    assert tokens_module._bundled_encoding_path() == module_file  # noqa: SLF001


def test_bundled_encoding_path_none_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(tokens_module.sys, "_MEIPASS", raising=False)
    monkeypatch.setattr(tokens_module, "__file__", str(tmp_path / "tool.py"))
    assert tokens_module._bundled_encoding_path() is None  # noqa: SLF001


def test_seed_bundled_encoding_noop_without_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(tokens_module.sys, "_MEIPASS", raising=False)
    monkeypatch.setattr(tokens_module, "__file__", str(tmp_path / "tool.py"))
    monkeypatch.setattr(tokens_module, "_bundled_encoding_path", lambda: None)
    tokens_module._seed_bundled_encoding()  # noqa: SLF001
    assert not (tmp_path / "data-gym-cache").exists()


def test_seed_bundled_encoding_rejects_hash_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundled = _write_bundled(tmp_path, b"not the real table")
    monkeypatch.setattr(tokens_module, "_bundled_encoding_path", lambda: bundled)
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path / "cache"))
    tokens_module._seed_bundled_encoding()  # noqa: SLF001
    assert not (tmp_path / "cache").exists()


def test_seed_bundled_encoding_writes_cache_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = b"fake-but-hash-checked"
    bundled = _write_bundled(tmp_path, data)
    monkeypatch.setattr(tokens_module, "_bundled_encoding_path", lambda: bundled)
    monkeypatch.setattr(
        tokens_module, "_ENCODING_SHA256", hashlib.sha256(data).hexdigest()
    )
    cache = tmp_path / "cache"
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(cache))
    tokens_module._seed_bundled_encoding()  # noqa: SLF001
    assert (cache / _cache_key()).read_bytes() == data
    # Second run with an identical cache entry is a no-op.
    tokens_module._seed_bundled_encoding()  # noqa: SLF001
    assert (cache / _cache_key()).read_bytes() == data


def test_seed_bundled_encoding_replaces_stale_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = b"fresh-table"
    bundled = _write_bundled(tmp_path, data)
    monkeypatch.setattr(tokens_module, "_bundled_encoding_path", lambda: bundled)
    monkeypatch.setattr(
        tokens_module, "_ENCODING_SHA256", hashlib.sha256(data).hexdigest()
    )
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / _cache_key()).write_bytes(b"stale")
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(cache))
    tokens_module._seed_bundled_encoding()  # noqa: SLF001
    assert (cache / _cache_key()).read_bytes() == data


def test_seed_bundled_encoding_tolerates_unreadable_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Vanished(Path):  # type: ignore[type-arg]
        def read_bytes(self) -> bytes:
            raise OSError("gone")

    monkeypatch.setattr(
        tokens_module, "_bundled_encoding_path", lambda: _Vanished(tmp_path / "x")
    )
    tokens_module._seed_bundled_encoding()  # noqa: SLF001


def test_seed_bundled_encoding_tolerates_unreadable_cache_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = b"table"
    bundled = _write_bundled(tmp_path, data)
    monkeypatch.setattr(tokens_module, "_bundled_encoding_path", lambda: bundled)
    monkeypatch.setattr(
        tokens_module, "_ENCODING_SHA256", hashlib.sha256(data).hexdigest()
    )
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / _cache_key()).write_bytes(b"stale")
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(cache))

    original_read_bytes = Path.read_bytes

    def _unreadable(self: Path) -> bytes:
        if self.name == _cache_key():
            raise OSError("gone")
        return original_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _unreadable)
    tokens_module._seed_bundled_encoding()  # noqa: SLF001
    monkeypatch.setattr(Path, "read_bytes", original_read_bytes)
    assert (cache / _cache_key()).read_bytes() == b"stale"


def test_seed_bundled_encoding_cleans_up_temp_on_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = b"table"
    bundled = _write_bundled(tmp_path, data)
    monkeypatch.setattr(tokens_module, "_bundled_encoding_path", lambda: bundled)
    monkeypatch.setattr(
        tokens_module, "_ENCODING_SHA256", hashlib.sha256(data).hexdigest()
    )
    cache = tmp_path / "cache"
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(cache))

    def _failing_replace(_self: Path, _target: Path) -> Path:
        raise OSError("rename failed")

    monkeypatch.setattr(Path, "replace", _failing_replace)
    tokens_module._seed_bundled_encoding()  # noqa: SLF001
    assert not list(cache.glob("*.tmp"))


def test_seed_bundled_encoding_tolerates_unwritable_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = b"table"
    bundled = _write_bundled(tmp_path, data)
    monkeypatch.setattr(tokens_module, "_bundled_encoding_path", lambda: bundled)
    monkeypatch.setattr(
        tokens_module, "_ENCODING_SHA256", hashlib.sha256(data).hexdigest()
    )
    blocker = tmp_path / "blocker"
    blocker.write_bytes(b"file, not a dir")
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(blocker / "cache"))
    tokens_module._seed_bundled_encoding()  # noqa: SLF001  # must not raise


def test_count_tokens_falls_back_without_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tokens_module, "_get_encoder", lambda: None)
    assert count_tokens("") == 0
    assert count_tokens("abcd") == 1
    assert count_tokens("abc") == 1


def test_truncate_tool_output_within_budget_is_unchanged() -> None:
    assert truncate_tool_output("hello") == "hello"
    assert truncate_tool_output("hello", max_tokens=0) == "hello"
    assert truncate_tool_output("", max_tokens=10) == ""


def test_truncate_tool_output_over_budget_keeps_head_and_notice() -> None:
    text = "word " * 1000
    truncated = truncate_tool_output(text, max_tokens=10)
    assert truncated.startswith("word word")
    assert "[output truncated" in truncated
    assert "tokens (limit: 10 tokens)" in truncated
    assert is_truncated_output(truncated)
    assert not is_truncated_output(text)


def test_truncate_tool_output_is_idempotent() -> None:
    truncated = truncate_tool_output("word " * 1000, max_tokens=10)
    assert truncate_tool_output(truncated, max_tokens=10) == truncated


def test_truncate_tool_output_fallback_without_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tokens_module, "_get_encoder", lambda: None)
    truncated = truncate_tool_output("abcdefghij" * 100, max_tokens=10)
    assert "[output truncated" in truncated
    assert truncated.startswith("abcdefghij")


def test_execute_tool_truncates_huge_output(tmp_path: Path) -> None:
    path = tmp_path / "big.txt"
    path.write_text("word " * (MAX_TOOL_TOKENS + 5000), encoding="utf-8")
    result = execute_tool("read_file", {"path": str(path)})
    assert is_truncated_output(result)
    assert "[output truncated" in result


def test_truncate_tool_output_marker_inside_content_does_not_exempt() -> None:
    # Regression for fail/fail.log: the model grepped a session log
    # that itself recorded a truncated result, so the raw output
    # contained "[output truncated …]" in its middle. The old
    # substring check exempted the whole 323k-character dump, which
    # landed in the history uncut (112634 tokens) and pushed the
    # next request to 288071 > 262144.
    text = (
        "head line\n"
        "[output truncated by the harness: the original output was "
        "23229 tokens (limit: 16384 tokens); the remainder was dropped"
        " so the context is not flooded. Re-run with narrower output"
        " (e.g. head, grep, or a smaller range) if you need the rest.]\n"
        + "word "
        * (MAX_TOOL_TOKENS + 5000)
    )
    assert not is_truncated_output(text)
    truncated = truncate_tool_output(text)
    assert is_truncated_output(truncated)
    assert truncated.startswith("head line")
    assert count_tokens(truncated) <= MAX_TOOL_TOKENS + 64
    # Truncating the truncated result again is a no-op.
    assert truncate_tool_output(truncated) == truncated


def test_is_truncated_output_requires_a_harness_notice() -> None:
    assert not is_truncated_output("[output truncated")
    assert not is_truncated_output("x\n[output truncated by the harness: …]\ntail")
    assert not is_truncated_output(
        "x\n[output truncated by the harness: the original output was 1 tokens "
        "(limit: 2 tokens); done.] extra",
    )
    assert is_truncated_output(
        "x\n[output truncated by the harness: the original output was 1 tokens "
        "(limit: 2 tokens); done.]",
    )


def test_execute_tool_truncates_output_containing_marker(tmp_path: Path) -> None:
    # A file whose body embeds a previous truncation notice must
    # still be capped (the notice is data, not an exemption).
    path = tmp_path / "marker.txt"
    path.write_text(
        "1: [output truncated by the harness: the original output was "
        "9 tokens (limit: 16384 tokens); the remainder was dropped.]\n"
        + "word "
        * (MAX_TOOL_TOKENS + 5000),
        encoding="utf-8",
    )
    result = execute_tool("read_file", {"path": str(path)})
    assert is_truncated_output(result)
    assert count_tokens(result) <= MAX_TOOL_TOKENS + 64


def test_execute_tool_write_then_read_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "round.txt"
    execute_tool("write_file", {"path": str(path), "content": "alpha\nbeta\n"})
    assert execute_tool("read_file", {"path": str(path), "start_line": 2}) == "2: beta"
    execute_tool(
        "edit_file", {"path": str(path), "old_text": "beta", "new_text": "gamma"}
    )
    assert read_file(str(path)) == "1: alpha\n2: gamma"
