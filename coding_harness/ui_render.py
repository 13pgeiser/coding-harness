"""Rendering tool calls/results and the not-in-Docker banner."""

from __future__ import annotations

import json
import os
import time
from typing import TYPE_CHECKING, Any

from rich.panel import Panel
from rich.text import Text

from .tokens import is_truncated_output
from .ui_panels import (
    MAX_TOOL_LINES,
    cap_lines,
    diff_renderable,
    tool_panel,
    warning_panel,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from rich.console import Console

__all__ = [
    "NON_DOCKER_WARNING_SECONDS",
    "is_in_docker",
    "render_tool_call",
    "render_tool_result",
    "split_shell_output",
    "warn_if_not_in_docker",
]
#: How long the not-in-Docker warning banner is held on screen.
NON_DOCKER_WARNING_SECONDS = 2.0
_DOCKER_ENV_FILES = ("/.dockerenv", "/run/.containerenv")
_DOCKER_CONTAINER_VALUES = frozenset(
    {"docker", "containerd", "podman", "systemd-nspawn", "lxc"},
)


def split_shell_output(result: str) -> tuple[str, str]:
    """Split a ``run_shell`` result into ``(stdout, stderr)``.

    ``run_shell`` reports output with ``STDOUT:`` and ``STDERR:``
    markers; anything without the marker is returned as the stdout
    part.
    """
    body = result.removeprefix("STDOUT:\n")
    stdout, separator, stderr = body.partition("\nSTDERR:\n")
    if separator:
        return stdout, stderr
    return body, ""


def is_in_docker(
    environ: Mapping[str, str] | None = None,
    *,
    exists: Callable[[str], bool] | None = None,
) -> bool:
    """Detect container execution via marker files or environment."""
    check = exists if exists is not None else os.path.exists
    if any(check(path) for path in _DOCKER_ENV_FILES):
        return True
    env = environ if environ is not None else os.environ
    if env.get("container", "").lower() in _DOCKER_CONTAINER_VALUES:
        return True
    return "KUBERNETES_SERVICE_HOST" in env


def warn_if_not_in_docker(
    console: Console,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Show a 2-second warning banner when not running in Docker.

    Returns ``True`` when the warning was shown (and the banner was
    held for :data:`NON_DOCKER_WARNING_SECONDS` before continuing).
    """
    if is_in_docker():
        return False
    console.print(
        Panel(
            Text(
                "WARNING: not running inside Docker. The harness can run "
                "arbitrary shell commands and modify files on this host.",
                style="bold red",
            ),
            title="Not running in Docker",
            border_style="red",
        ),
    )
    sleep(NON_DOCKER_WARNING_SECONDS)
    return True


def render_tool_call(console: Console, name: str, args: Any, *, step: int) -> None:  # noqa: ANN401
    """Render a white panel announcing a tool call for ``step``."""
    console.print(
        tool_panel(
            f"Step {step} · {name}",
            Text(json.dumps(args, indent=2, sort_keys=True), style="white"),
        ),
    )


def _first_arg(args: Mapping[str, Any], *names: str) -> Any:  # noqa: ANN401
    """Return the first present value among ``names`` in ``args``, or None."""
    for name in names:
        if name in args:
            return args[name]
    return None


def _render_shell_result(console: Console, result: str, *, max_lines: int) -> None:
    stdout, stderr = split_shell_output(result)
    if not stdout and not stderr:
        console.print(
            tool_panel(
                "run_shell result",
                Text("(no output)", style="dim"),
            ),
        )
        return
    text = Text()
    text.append("STDOUT:\n", style="dim")
    text.append(cap_lines(stdout, max_lines), style="green")
    text.append("\nSTDERR:\n", style="dim")
    text.append(cap_lines(stderr, max_lines), style="red")
    console.print(tool_panel("run_shell result", text))


def _render_write_result(
    console: Console,
    args: Mapping[str, Any],
    result: str,
    *,
    max_lines: int,
) -> None:
    content = _first_arg(args, "content", "contents", "text", "data")
    if isinstance(content, str):
        text = Text(result)
        text.append("\n\n")
        text.append(cap_lines(content, max_lines))
        console.print(tool_panel("write_file result", text))
        return
    console.print(
        tool_panel(
            "write_file result",
            Text(result, style="white"),
        ),
    )


def _render_edit_result(
    console: Console,
    args: Mapping[str, Any],
    result: str,
    *,
    max_lines: int,
) -> None:
    old = _first_arg(args, "old_text", "old_str", "search", "find")
    new = _first_arg(args, "new_text", "new_str", "replacement", "replace")
    if isinstance(old, str) and isinstance(new, str):
        text = Text(result + "\n")
        text.append_text(diff_renderable(old, new, max_lines=max_lines))
        console.print(tool_panel("edit_file result", text))
        return
    console.print(
        tool_panel(
            "edit_file result",
            Text(cap_lines(result, max_lines), style="white"),
        ),
    )


def render_tool_result(
    console: Console,
    name: str,
    args: Mapping[str, Any],
    result: str,
    *,
    max_lines: int = MAX_TOOL_LINES,
) -> None:
    """Render a white panel with the (display-capped) result of a tool.

    A result carrying the truncation marker (over ``MAX_TOOL_TOKENS``
    tokens) is also flagged with a yellow warning panel, so the user
    sees that the model only received the head of the output.
    """
    if is_truncated_output(result):
        console.print(
            warning_panel(
                f"{name} output exceeded the token limit and was truncated "
                "before being sent to the model.",
            ),
        )
    if result.startswith(("Error executing", "Unknown tool")):
        console.print(
            tool_panel(
                f"{name} result",
                Text(cap_lines(result, max_lines), style="red"),
            ),
        )
        return
    if name == "run_shell":
        _render_shell_result(console, result, max_lines=max_lines)
        return
    if name == "read_file":
        console.print(
            tool_panel(
                "read_file result",
                Text(cap_lines(result, max_lines), style="white"),
            ),
        )
        return
    if name == "write_file":
        _render_write_result(console, args, result, max_lines=max_lines)
        return
    if name == "edit_file":
        _render_edit_result(console, args, result, max_lines=max_lines)
        return
    console.print(
        tool_panel(
            f"{name} result",
            Text(cap_lines(result, max_lines), style="white"),
        ),
    )
