"""Rich panels, formatting and diff rendering for the harness.

Rendering only: this module never changes what a tool returns to the
model. ``MAX_TOOL_LINES`` caps what is *displayed* for a tool result
(``0`` disables capping); the model still receives the full result
from :func:`coding_harness.dispatch.execute_tool`.
"""

from __future__ import annotations

import difflib
from typing import TYPE_CHECKING, Any

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rich.console import RenderableType

__all__ = [
    "MAX_TOOL_LINES",
    "cap_lines",
    "compaction_panel",
    "diff_renderable",
    "error_panel",
    "format_context_usage",
    "format_elapsed_seconds",
    "format_elapsed_seconds_with_remaining",
    "format_step_header",
    "guard_panel",
    "make_console",
    "make_diff",
    "message_panel",
    "reasoning_panel",
    "tool_panel",
    "warning_panel",
]
#: Maximum number of lines displayed for a tool result (``0`` disables).
MAX_TOOL_LINES = 50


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
    so a fatal problem (e.g. no ``--prompt``, no ``--init`` and no
    ``TASK.md``) is evident to the user instead of blending into
    normal output.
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


def compaction_panel(text: str, *, title: str = "Context compaction") -> Panel:
    """Return a blue panel showing the result of a compaction.

    The panel carries the original prompt plus the new summary, so
    the result of the compaction is obvious to the user. Blue is
    distinct from the white tool panels, violet assistant messages,
    orange reasoning, red interventions and yellow warnings.
    """
    return Panel(
        Text(text, style="bold blue"),
        title=title,
        border_style="blue",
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
