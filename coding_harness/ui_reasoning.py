"""Live reasoning display and elapsed-time spinners."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

from rich.live import Live
from rich.progress import (
    Progress,
    ProgressColumn,
    SpinnerColumn,
    TextColumn,
)
from rich.text import Text, divide_line

from .ui_panels import format_elapsed_seconds_with_remaining, reasoning_panel

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from rich.console import Console
    from rich.panel import Panel
    from rich.progress import Task

__all__ = [
    "ElapsedSecondsColumn",
    "ReasoningDisplay",
    "elapsed_spinner",
    "visible_reasoning_lines",
]
#: Border rows (top and bottom) reserved for the reasoning panel.
_REASONING_CHROME_LINES = 2
#: Cells reserved for the reasoning panel's border and padding
#: (one cell each side for the border, one each side for padding).
_REASONING_CHROME_CELLS = 4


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
