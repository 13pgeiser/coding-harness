"""Dispatch from the agent loop: ``execute_tool`` and its handlers.

Dispatch accepts common aliases for the advertised argument names
and reports every failure as a string (never by raising), so the
model can read the error and retry. Results over ``MAX_TOOL_TOKENS``
are truncated before being returned.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .files import edit_file, read_file, write_file
from .shell import run_shell
from .tokens import truncate_tool_output
from .tool_args import coerce_line_number
from .tool_defs import ToolError

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["execute_tool"]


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
    timeout = _tool_timeout_seconds(args)
    if timeout is None:
        return run_shell(_required_alias(args, "command", tool="run_shell"))
    return run_shell(
        _required_alias(args, "command", tool="run_shell"),
        timeout=timeout,
    )


def _tool_timeout_seconds(args: dict[str, Any]) -> float | None:
    """Return the optional per-call ``timeout`` override, or ``None``.

    Accepts positive ints/floats (and numeric strings) of seconds;
    anything else is ignored, leaving the default timeout in place.
    """
    value = args.get("timeout")
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if value > 0 else None
    if isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None
        return number if number > 0 else None
    return None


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
        limit = coerce_line_number(limit_value, name="limit")
        start = (
            1
            if start_name is None
            else coerce_line_number(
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
    model. A result over :data:`MAX_TOOL_TOKENS` tokens is truncated
    (with a notice) before it is returned, so one tool call cannot
    flood the context.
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
        result = handler(args)
    except ToolError as exc:
        result = f"Error executing {name}: {exc}"
    except Exception as exc:  # noqa: BLE001 -- failures must reach the model
        result = f"Error executing {name}: {exc}"
    return truncate_tool_output(result)
