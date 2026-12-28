"""Rich-based terminal UI for the coding harness.

Rendering only: this module never changes what a tool returns to the
model. ``MAX_TOOL_LINES`` caps what is *displayed* for a tool result
(``0`` disables capping); the model still receives the full result
from :func:`coding_harness.tool.execute_tool`.
"""

from __future__ import annotations

import difflib
import json
import os
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    Progress,
    ProgressColumn,
    SpinnerColumn,
    TextColumn,
)
from rich.text import Text, divide_line

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping, Sequence

    from rich.console import RenderableType
    from rich.progress import Task

__all__ = [
    "MAX_TOOL_LINES",
    "NON_DOCKER_WARNING_SECONDS",
    "ElapsedSecondsColumn",
    "ReasoningDisplay",
    "cap_lines",
    "diff_renderable",
    "elapsed_spinner",
    "error_panel",
    "format_context_usage",
    "format_elapsed_seconds",
    "format_elapsed_seconds_with_remaining",
    "format_step_header",
    "guard_panel",
    "is_in_docker",
    "make_console",
    "make_diff",
    "message_panel",
    "reasoning_panel",
    "render_tool_call",
    "render_tool_result",
    "split_shell_output",
    "tool_panel",
    "visible_reasoning_lines",
    "warn_if_not_in_docker",
    "warning_panel",
]

#: Maximum number of lines displayed for a tool result (``0`` disables).
MAX_TOOL_LINES = 50
#: How long the not-in-Docker warning banner is held on screen.
NON_DOCKER_WARNING_SECONDS = 2.0
#: Border rows (top and bottom) reserved for the reasoning panel.
_REASONING_CHROME_LINES = 2
#: Cells reserved for the reasoning panel's border and padding
#: (one cell each side for the border, one each side for padding).
_REASONING_CHROME_CELLS = 4
_DOCKER_ENV_FILES = ("/.dockerenv", "/run/.containerenv")
_DOCKER_CONTAINER_VALUES = frozenset(
    {"docker", "containerd", "podman", "systemd-nspawn", "lxc"},
)


def make_console(**kwargs: Any) -> Console:  # noqa: ANN401
    """Return a :class:`rich.console.Console` in the 256-colour system.

    Rich's default (``color_system="auto"``) detects the colour system
    from ``TERM``/``COLORTERM`` and classifies plain ``TERM=xterm``
    (and anything without a ``256color``/``kitty`` suffix) as the
    16-colour ``standard`` system. There ``dark_orange`` downgrades to
    bright red (``91``), so reasoning looked red instead of orange.
    Forcing ``"256"`` keeps the vivid orange (``38;5;208``) on such
    terminals; truecolour terminals render the same code correctly.
    Every harness console must come from here: Rich caches parsed
    styles process-wide, so mixing a 16-colour and a 256-colour
    console would poison the first console's ANSI codes into the
    second.

    ``highlight=False`` keeps the plain ``console.print(...)`` calls
    (step headers, the prompt) free of repr-style highlighting of
    numbers and URLs; the panels style their own text explicitly.
    """
    return Console(color_system="256", highlight=False, **kwargs)


def cap_lines(text: str, max_lines: int = MAX_TOOL_LINES) -> str:
    """Return ``text`` capped at ``max_lines`` lines for display.

    A cap of ``0`` (or less) disables capping. When lines are hidden,
    a trailing line reports how many were hidden.
    """
    if max_lines <= 0:
        return text
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text
    hidden = len(lines) - max_lines
    return "\n".join(
        [*lines[:max_lines], f"... ({hidden} more line(s) hidden)"],
    )


def _wrapped_line_count(line: str, width: int) -> int:
    """Return how many rendered rows one source line occupies at ``width``.

    Mirrors :meth:`rich.text.Text.wrap` for the panel's text: tabs are
    expanded first and words longer than ``width`` fold onto new rows.
    """
    text = Text(line)
    text.expand_tabs()
    return len(divide_line(text.plain, width, fold=True)) + 1


def visible_reasoning_lines(
    lines: Sequence[str],
    terminal_height: int,
    terminal_width: int,
) -> list[str]:
    """Return the latest reasoning lines that fit in the terminal.

    The budget is in *rendered* rows, not source lines: a long source
    line wraps onto several rows inside the panel (whose inner width
    is ``terminal_width`` minus the border and padding), so counting
    source lines alone let the panel grow past the terminal height
    and Rich replaced its last row with a red ``...`` ellipsis. The
    newest lines are kept whole and at least one line is always
    returned.
    """
    budget = max(1, terminal_height - _REASONING_CHROME_LINES)
    width = max(1, terminal_width - _REASONING_CHROME_CELLS)
    visible: list[str] = []
    used = 0
    for line in reversed(lines):
        rows = _wrapped_line_count(line, width)
        if visible and used + rows > budget:
            break
        visible.append(line)
        used += rows
    visible.reverse()
    return visible


def make_diff(old_text: str, new_text: str) -> str:
    """Return a unified diff of ``old_text`` and ``new_text``."""
    return "\n".join(
        difflib.unified_diff(
            old_text.splitlines(),
            new_text.splitlines(),
            fromfile="before",
            tofile="after",
            lineterm="",
        ),
    )


def _diff_line_style(line: str) -> str:
    """Return the colour for one unified-diff line."""
    if line.startswith(("+++", "---")):
        return "dim"
    if line.startswith("+"):
        return "green"
    if line.startswith("-"):
        return "red"
    if line.startswith("@@"):
        return "cyan"
    return ""


def _diff_text(lines: Sequence[str]) -> Text:
    """Build coloured ``Text`` from unified-diff lines."""
    text = Text()
    for index, line in enumerate(lines):
        if index:
            text.append("\n")
        text.append(line, style=_diff_line_style(line))
    return text


def diff_renderable(
    old_text: str,
    new_text: str,
    *,
    max_lines: int = MAX_TOOL_LINES,
) -> Text:
    """Return a coloured, display-capped unified diff of two texts."""
    capped = cap_lines(make_diff(old_text, new_text), max_lines)
    return _diff_text(capped.splitlines())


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


def message_panel(content: str, *, title: str = "Assistant") -> Panel:
    """Return a vivid violet panel for a message from the model."""
    return Panel(
        Text(content, style="bright_magenta"),
        title=title,
        border_style="bright_magenta",
    )


def guard_panel(text: str, *, title: str = "Loop detected") -> Panel:
    """Return a red panel for a loop-detection intervention.

    Interventions must be evident to the user: this is the only
    red-bordered panel in the UI, so a blocked repeated action or a
    detected cycle stands out from white tool panels and violet
    assistant messages. It mirrors :func:`warn_if_not_in_docker`'s
    banner in spirit but is printed inline when the guard acts.
    """
    return Panel(
        Text(text, style="bold red"),
        title=title,
        border_style="red",
    )


def error_panel(text: str, *, title: str = "Error") -> Panel:
    """Return a red panel for a fatal error shown before the run starts.

    Like :func:`guard_panel`, it uses the red border and bold-red text
    so a fatal problem (e.g. no ``--prompt`` and no ``TASK.md``) is
    evident to the user instead of blending into normal output.
    """
    return Panel(
        Text(text, style="bold red"),
        title=title,
        border_style="red",
    )


def warning_panel(text: str, *, title: str = "Tool output truncated") -> Panel:
    """Return a yellow panel flagging a truncated tool result.

    Used when a tool result exceeded ``MAX_TOOL_TOKENS`` and was cut
    before reaching the model (the model sees the notice inside the
    truncated result itself; this panel makes it visible to the user).
    """
    return Panel(
        Text(text, style="bold yellow"),
        title=title,
        border_style="yellow",
    )


def reasoning_panel(text: str) -> Panel:
    """Return a vivid-orange panel holding (the tail of) reasoning text.

    ``dark_orange`` is 256-colour 208 (#FF8700), a vivid orange. It
    only stays orange when the console renders in the 256-colour (or
    truecolour) system: on a 16-colour console Rich downgrades it to
    bright red (``91``), which is what made reasoning look red. The
    previous ``orange3`` (#D78700) downgraded to dull yellow (``33``),
    rendered as brown. Consoles created by :func:`make_console` force
    the 256-colour system, so this panel renders as orange on
    terminals whose ``TERM``/``COLORTERM`` Rich would otherwise
    classify as 16-colour.
    """
    return Panel(
        Text(text, style="dark_orange"),
        title="Reasoning",
        border_style="dark_orange",
    )


def tool_panel(title: str, renderable: RenderableType) -> Panel:
    """Return a white-bordered panel for a tool call or result."""
    return Panel(renderable, title=title, border_style="white")


def format_context_usage(used: int | None, limit: int | None) -> str:
    """Format current/maximum context usage for a step header."""
    if used is None and limit is None:
        return "context: unknown"
    if used is None:
        return f"context: ?/{limit}"
    if not limit:
        return f"context: {used}/?"
    return f"context: {used}/{limit} ({used / limit * 100:.1f}%)"


def format_step_header(
    step: int, used: int | None = None, limit: int | None = None
) -> str:
    """Format the ``Step N`` header showing context usage."""
    return f"Step {step} · {format_context_usage(used, limit)}"


def format_elapsed_seconds(elapsed: float | None) -> str:
    """Format an elapsed duration as seconds, e.g. ``"3.2s"``.

    ``None`` (the task has not started) renders as ``"0.0s"``;
    negative values are clamped to zero.
    """
    return f"{max(0.0, elapsed or 0.0):.1f}s"


def format_elapsed_seconds_with_remaining(
    elapsed: float | None, total: float | None
) -> str:
    """Format elapsed seconds together with the time left in a budget.

    With a positive ``total`` (the step timeout bounding the wait)
    the result is ``"<elapsed>s / <remaining>s"``, e.g.
    ``"50.7s / 3549.3s"``; the remaining time is clamped at zero once
    the budget is exhausted. Without a positive total only the
    elapsed time is shown.
    """
    if total is None or total <= 0:
        return format_elapsed_seconds(elapsed)
    remaining = total - max(0.0, elapsed or 0.0)
    return f"{format_elapsed_seconds(elapsed)} / {max(0.0, remaining):.1f}s"


class ElapsedSecondsColumn(ProgressColumn):
    """Render the time elapsed for a task as seconds, e.g. ``3.2s``.

    Unlike Rich's ``TimeElapsedColumn`` (``0:00:00``), the value is a
    plain seconds count with one decimal place, so a wait of a few
    seconds is visible instead of reading ``0:00:00``. The live value
    comes from ``task.elapsed``; once the task finishes it freezes
    on ``task.finished_time``, mirroring ``TimeElapsedColumn``. When
    the task has a positive ``total`` (the step timeout bounding the
    wait) the remaining time is shown too, as
    ``"<elapsed>s / <remaining>s"``.

    The value is rendered in ``dark_orange`` — the same vivid orange
    as the reasoning panel — instead of Rich's default yellow
    ``progress.elapsed`` style, so the timer matches the reasoning
    colour on 256-colour consoles.
    """

    def render(self, task: Task) -> Text:
        """Show the elapsed (and, when bounded, remaining) time for ``task``."""
        elapsed = task.finished_time if task.finished else task.elapsed
        return Text(
            format_elapsed_seconds_with_remaining(elapsed, task.total),
            style="dark_orange",
        )


@contextmanager
def elapsed_spinner(
    console: Console, label: str, *, total: float | None = None
) -> Generator[None, None, None]:
    """Show a spinner counting elapsed seconds while the block runs.

    With a positive ``total`` (the step timeout bounding the block)
    the timer also shows the time remaining until the step would be
    cancelled, as ``"<elapsed>s / <remaining>s"``. Without one, only
    the elapsed time is shown.
    """
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        ElapsedSecondsColumn(),
        console=console,
    ) as progress:
        progress.add_task(
            label, total=total if total is not None and total > 0 else None
        )
        yield


class ReasoningDisplay:
    """Live orange panel showing the latest lines of model reasoning.

    The panel is created lazily, on the first reasoning text: until
    then nothing is shown, so a response that has not started sending
    reasoning yet (or never does) never displays an empty panel.
    On a terminal the panel is then refreshed as chunks arrive and
    only the lines that fit in the current window are shown (the
    tail). Without a terminal the reasoning is printed once, on
    :meth:`stop`.
    """

    def __init__(self, console: Console) -> None:
        """Create a reasoning display writing to ``console``."""
        self._console = console
        self._buffer = ""
        self._live: Live | None = None

    def append(self, text: str) -> None:
        """Append reasoning text, starting the live panel if needed.

        The first non-empty text starts live rendering on a terminal;
        later text refreshes the panel. Without a terminal the text
        is only buffered until :meth:`stop`.
        """
        if not text:
            return
        self._buffer += text
        if self._live is not None:
            self._live.update(self._panel())
        elif self._console.is_terminal:
            self._live = Live(
                self._panel(),
                console=self._console,
                refresh_per_second=10,
                # Backstop for a single line that wraps past the
                # terminal height on its own: crop silently instead
                # of letting Rich overwrite the last row with a red
                # "..." ellipsis.
                vertical_overflow="crop",
            )
            self._live.start()

    def stop(self) -> None:
        """Stop live rendering, or print the accumulated reasoning once."""
        if self._live is not None:
            self._live.stop()
            self._live = None
            return
        if self._buffer:
            self._console.print(self._panel())

    def _panel(self) -> Panel:
        visible = visible_reasoning_lines(
            self._buffer.splitlines(),
            self._console.height,
            self._console.width,
        )
        return reasoning_panel("\n".join(visible))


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
    if "[output truncated" in result:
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
