"""Tools the agent can use: shell execution and file access.

The public entry point for the agent loop is :func:`execute_tool`, which
dispatches by name and reports every failure as a string (never by
raising), so the model can read the error and retry.  The individual
``read_file`` / ``write_file`` / ``edit_file`` / ``run_shell``
functions raise :class:`ToolError` with a clear message on invalid
input or impossible operations instead of failing silently.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from collections.abc import Callable

    from openai.types.chat import ChatCompletionToolUnionParam

__all__ = [
    "MAX_READ_LINES",
    "ToolError",
    "edit_file",
    "execute_tool",
    "read_file",
    "run_shell",
    "tool_names",
    "tools",
    "write_file",
]

#: Maximum number of lines a single ``read_file`` call may return.
MAX_READ_LINES = 2000
_SHELL_TIMEOUT_SECONDS = 240


class ToolError(ValueError):
    """A tool operation that cannot be performed (bad input or I/O error)."""


# 1. Define the tools the agent can use.
tools: list[ChatCompletionToolUnionParam] = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": (
                "Execute a shell command (e.g., run python scripts, pytest, ls, git)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to run",
                    },
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a UTF-8 text file and return its contents with 1-based "
                "line numbers (for example '12: some text'). Use start_line "
                "and end_line (both 1-based and inclusive) to read only a "
                "range of lines; an end_line beyond the last line is clamped "
                "to the end of file. At most 2000 lines are returned per "
                "call. Fails if the file does not exist, is not a regular "
                "UTF-8 text file, or the range is invalid."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Path to the file to read (relative to the "
                            "current directory or absolute)."
                        ),
                    },
                    "start_line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": (
                            "First line to return, 1-based and inclusive (default: 1)."
                        ),
                    },
                    "end_line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": (
                            "Last line to return, 1-based and inclusive "
                            "(default: last line). Values beyond the end "
                            "of the file are clamped."
                        ),
                    },
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Write content to a file, creating it (including any "
                "missing parent directories) or overwriting it if it "
                "already exists. The write is atomic: the new content "
                "replaces the old file only after it has been fully "
                "written, and an existing file's permissions are kept."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Path of the file to create or overwrite "
                            "(relative to the current directory or absolute)."
                        ),
                    },
                    "content": {
                        "type": "string",
                        "description": "The complete new content of the file.",
                    },
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace exact text in a UTF-8 text file. old_text must "
                "occur exactly once unless replace_all is true; new_text "
                "may be empty to delete old_text. Fails if the file does "
                "not exist, old_text is not found, or it occurs more than "
                "once without replace_all. Use read_file first and copy "
                "old_text exactly, including whitespace and indentation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Path of the file to edit (relative to the "
                            "current directory or absolute)."
                        ),
                    },
                    "old_text": {
                        "type": "string",
                        "description": "Exact text to find and replace.",
                    },
                    "new_text": {
                        "type": "string",
                        "description": "Replacement text (may be empty).",
                    },
                    "replace_all": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Replace every occurrence of old_text "
                            "(default: false, require exactly one)."
                        ),
                    },
                },
                "required": ["path", "old_text", "new_text"],
                "additionalProperties": False,
            },
        },
    },
]


def tool_names() -> list[str]:
    """Return the names of the advertised tools, in advertisement order."""
    return [cast("dict[str, Any]", tool)["function"]["name"] for tool in tools]


# 2. Helpers -----------------------------------------------------------------


def _require_string(value: Any, *, name: str, allow_empty: bool = False) -> str:  # noqa: ANN401
    """Return ``value`` as a string, or raise ToolError explaining why not."""
    if not isinstance(value, str):
        raise ToolError(
            f"Argument '{name}' must be a string, got {type(value).__name__}.",
        )
    if not allow_empty and not value.strip():
        raise ToolError(f"Argument '{name}' must not be empty.")
    return value


def _path_from(value: Any, *, name: str) -> Path:  # noqa: ANN401
    """Build a Path from an argument, rejecting non-strings and NUL bytes."""
    text = _require_string(value, name=name)
    if "\x00" in text:
        raise ToolError(f"Invalid path for '{name}': {text!r} contains a NUL byte.")
    return Path(text)


def _coerce_line_number(value: Any, *, name: str) -> int:  # noqa: ANN401
    """Coerce an int or integer string to a 1-based line number."""
    if isinstance(value, bool):
        raise ToolError(f"Argument '{name}' must be an integer, got {value!r}.")
    if isinstance(value, int):
        number = value
    elif isinstance(value, str):
        try:
            number = int(value.strip(), 10)
        except ValueError as exc:
            raise ToolError(
                f"Argument '{name}' must be an integer, got {value!r}.",
            ) from exc
    else:
        raise ToolError(
            f"Argument '{name}' must be an integer, got {value!r} "
            f"({type(value).__name__}).",
        )
    if number < 1:
        raise ToolError(f"Argument '{name}' must be at least 1, got {number}.")
    return number


def _read_text_file(path: Path) -> str:
    """Read a regular UTF-8 text file, preserving line endings."""
    if not path.exists():
        raise ToolError(f"File not found: {path}")
    if path.is_dir():
        raise ToolError(f"Path is a directory, not a file: {path}")
    if not path.is_file():
        raise ToolError(f"Path is not a regular file: {path}")
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return handle.read()
    except UnicodeDecodeError as exc:
        raise ToolError(
            f"File is not valid UTF-8 text: {path} ({exc})",
        ) from exc
    except OSError as exc:
        raise ToolError(f"Cannot read file {path}: {exc}") from exc


def _atomic_write_text(path: Path, content: str) -> None:
    """Write ``content`` to ``path`` atomically, creating parent directories.

    The content is written to a temporary file in the same directory
    and renamed over ``path`` only once complete, so a failed write
    never leaves a truncated file behind. An existing file's
    permission bits are preserved.
    """
    if path.is_dir():
        raise ToolError(f"Path is a directory, not a file: {path}")
    parent = path.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ToolError(
            f"Cannot create parent directory {parent} for {path}: {exc}",
        ) from exc
    try:
        mode = path.stat().st_mode
    except OSError:
        mode = None
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=str(parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            tmp_path.chmod(mode)
        tmp_path.replace(path)
    except (OSError, UnicodeEncodeError, ValueError) as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise ToolError(f"Cannot write file {path}: {exc}") from exc


# 3. Tool implementations ----------------------------------------------------


def run_shell(command: str) -> str:
    """Run a shell command and return its stdout and stderr."""
    text = _require_string(command, name="command")
    try:
        result = subprocess.run(  # noqa: S602 -- run_shell is intentionally a shell
            text,
            check=False,
            capture_output=True,
            shell=True,
            text=True,
            timeout=_SHELL_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ToolError(f"Failed to execute command: {exc}") from exc
    return f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"


def read_file(
    path: str,
    start_line: int | str | None = None,
    end_line: int | str | None = None,
) -> str:
    """Read lines ``start_line``..``end_line`` (1-based, inclusive) of a file.

    Both bounds default to the whole file; ``end_line`` beyond the
    last line is clamped. The returned lines are prefixed with their
    1-based line numbers. Raises ToolError for a missing/non-text
    file, an invalid or out-of-range range, or a range longer than
    ``MAX_READ_LINES``.
    """
    target = _path_from(path, name="path")
    start = (
        1
        if start_line is None
        else _coerce_line_number(
            start_line,
            name="start_line",
        )
    )
    end = None if end_line is None else _coerce_line_number(end_line, name="end_line")
    if end is not None and end < start:
        raise ToolError(
            f"end_line ({end}) must not be before start_line ({start}).",
        )
    text = _read_text_file(target)
    lines = text.splitlines()
    total = len(lines)
    if total == 0:
        if start > 1:
            raise ToolError(
                f"start_line {start} is beyond end of file: {target} "
                "is empty (0 lines).",
            )
        return "File is empty (0 lines)."
    if start > total:
        raise ToolError(
            f"start_line {start} is beyond end of file: {target} has {total} "
            f"line(s); use start_line between 1 and {total}.",
        )
    last = total if end is None else min(end, total)
    if last - start + 1 > MAX_READ_LINES:
        raise ToolError(
            f"Requested range {start}-{last} ({last - start + 1} lines) "
            f"exceeds the maximum of {MAX_READ_LINES} lines per read_file "
            f"call; narrow the range (for example start_line={start}, "
            f"end_line={start + MAX_READ_LINES - 1}).",
        )
    return "\n".join(f"{n}: {lines[n - 1]}" for n in range(start, last + 1))


def write_file(path: str, content: str) -> str:
    """Create or overwrite ``path`` with ``content`` (atomically)."""
    target = _path_from(path, name="path")
    text = _require_string(content, name="content", allow_empty=True)
    existed = target.is_file()
    _atomic_write_text(target, text)
    verb = "Overwrote" if existed else "Created"
    return f"{verb} {target} ({len(text)} characters)."


def edit_file(
    path: str,
    old_text: str,
    new_text: str,
    *,
    replace_all: bool = False,
) -> str:
    """Replace ``old_text`` with ``new_text`` in ``path`` (atomically).

    By default ``old_text`` must occur exactly once; pass
    ``replace_all=True`` to replace every occurrence. Raises
    ToolError if the file is missing/non-text, ``old_text`` is empty
    or not found, occurs more than once without ``replace_all``, or
    equals ``new_text``.
    """
    target = _path_from(path, name="path")
    old = _require_string(old_text, name="old_text")
    new = _require_string(new_text, name="new_text", allow_empty=True)
    if not isinstance(replace_all, bool):
        raise ToolError(
            f"Argument 'replace_all' must be a boolean, "
            f"got {type(replace_all).__name__}.",
        )
    if old == new:
        raise ToolError("old_text and new_text are identical; nothing to change.")
    text = _read_text_file(target)
    count = text.count(old)
    if count == 0:
        raise ToolError(
            f"old_text not found in {target}; edit_file requires the exact "
            "text to replace. Re-read the file with read_file and copy "
            "old_text exactly, including whitespace and indentation.",
        )
    if count > 1 and not replace_all:
        raise ToolError(
            f"old_text occurs {count} times in {target}; include more "
            "surrounding context to make it unique, or pass "
            "replace_all=true to replace every occurrence.",
        )
    updated = text.replace(old, new) if replace_all else text.replace(old, new, 1)
    _atomic_write_text(target, updated)
    noun = "occurrences" if count > 1 else "occurrence"
    return f"Edited {target}: replaced {count} {noun}."


# 4. Dispatch from the agent loop ---------------------------------------------


def _get_alias(args: dict[str, Any], *names: str) -> tuple[str | None, Any]:
    """Return ``(name, value)`` for the first alias present in ``args``."""
    for name in names:
        if name in args:
            return name, args[name]
    return None, None


def _required_alias(args: dict[str, Any], *names: str, tool: str) -> Any:  # noqa: ANN401
    """Return the value of a required argument, or raise ToolError."""
    name, value = _get_alias(args, *names)
    if name is None:
        accepted = " or ".join(f"'{alias}'" for alias in names)
        raise ToolError(f"Missing required argument {accepted} for {tool}.")
    return value


def _run_shell_tool(args: dict[str, Any]) -> str:
    """Dispatch ``run_shell`` from a model-supplied argument dict."""
    return run_shell(_required_alias(args, "command", tool="run_shell"))


def _read_file_tool(args: dict[str, Any]) -> str:
    """Dispatch ``read_file`` from a model-supplied argument dict.

    Besides the advertised ``path``/``start_line``/``end_line``,
    common aliases (``file_path``, ``start``, ``offset``, ``end``,
    ``stop_line``) and ``limit`` (number of lines from the start) are
    accepted; passing both ``end_line`` and ``limit`` is an error.
    """
    path = _required_alias(
        args,
        "path",
        "file_path",
        "filepath",
        "filename",
        tool="read_file",
    )
    start_name, start_value = _get_alias(args, "start_line", "start", "offset")
    end_name, end_value = _get_alias(args, "end_line", "end", "stop_line")
    limit_name, limit_value = _get_alias(args, "limit")
    if limit_name is not None:
        if end_name is not None:
            raise ToolError(
                "Pass either 'end_line' or 'limit' for read_file, not both.",
            )
        limit = _coerce_line_number(limit_value, name="limit")
        start = (
            1
            if start_name is None
            else _coerce_line_number(
                start_value,
                name="start_line",
            )
        )
        return read_file(path, start, start + limit - 1)
    return read_file(path, start_value, end_value)


def _write_file_tool(args: dict[str, Any]) -> str:
    """Dispatch ``write_file`` from a model-supplied argument dict."""
    path = _required_alias(
        args,
        "path",
        "file_path",
        "filepath",
        "filename",
        tool="write_file",
    )
    content = _required_alias(
        args,
        "content",
        "contents",
        "text",
        "data",
        tool="write_file",
    )
    return write_file(path, content)


def _edit_file_tool(args: dict[str, Any]) -> str:
    """Dispatch ``edit_file`` from a model-supplied argument dict."""
    path = _required_alias(
        args,
        "path",
        "file_path",
        "filepath",
        "filename",
        tool="edit_file",
    )
    old = _required_alias(
        args,
        "old_text",
        "old_str",
        "search",
        "find",
        tool="edit_file",
    )
    new = _required_alias(
        args,
        "new_text",
        "new_str",
        "replacement",
        "replace",
        tool="edit_file",
    )
    name, value = _get_alias(args, "replace_all", "all", "replace_everywhere")
    return edit_file(path, old, new, replace_all=False if name is None else value)


_HANDLERS: dict[str, Callable[[dict[str, Any]], str]] = {
    "run_shell": _run_shell_tool,
    "read_file": _read_file_tool,
    "write_file": _write_file_tool,
    "edit_file": _edit_file_tool,
}


def execute_tool(name: str, args: dict[str, Any]) -> str:
    """Execute a tool by name and return its output as a string.

    Unknown tools and execution failures (missing/invalid arguments,
    I/O errors, timeouts, unexpected errors) are reported as strings
    instead of raising, so the agent loop can feed them back to the
    model.
    """
    handler = _HANDLERS.get(name)
    if handler is None:
        return f"Unknown tool: {name}"
    if not isinstance(args, dict):
        return (
            f"Error executing {name}: arguments must be an object (dict), "
            f"got {type(args).__name__}."
        )
    try:
        return handler(args)
    except ToolError as exc:
        return f"Error executing {name}: {exc}"
    except Exception as exc:  # noqa: BLE001 -- failures must reach the model
        return f"Error executing {name}: {exc}"
