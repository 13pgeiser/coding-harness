"""Tests for coding_harness.ui (Rich terminal UI helpers)."""

from __future__ import annotations

import re
import time
from io import StringIO
from typing import TYPE_CHECKING

import pytest
from rich.progress import Task, TaskID
from rich.text import Text

from coding_harness import ui_render as ui_render_module
from coding_harness.tool import execute_tool
from coding_harness.ui import (
    MAX_TOOL_LINES,
    NON_DOCKER_WARNING_SECONDS,
    ElapsedSecondsColumn,
    ReasoningDisplay,
    cap_lines,
    compaction_panel,
    diff_renderable,
    elapsed_spinner,
    error_panel,
    format_context_usage,
    format_elapsed_seconds,
    format_elapsed_seconds_with_remaining,
    format_step_header,
    guard_panel,
    is_in_docker,
    make_console,
    make_diff,
    message_panel,
    reasoning_panel,
    render_tool_call,
    render_tool_result,
    split_shell_output,
    tool_panel,
    visible_reasoning_lines,
    warn_if_not_in_docker,
    warning_panel,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from rich.console import Console


def _console(
    *,
    force_terminal: bool = False,
    width: int | None = None,
    height: int | None = None,
) -> tuple[Console, StringIO]:
    stream = StringIO()
    console = make_console(
        file=stream,
        force_terminal=force_terminal,
        width=width,
        height=height,
    )
    return console, stream


def test_cap_lines_zero_disables_capping() -> None:
    text = "\n".join(f"line {i}" for i in range(1, 101))
    assert cap_lines(text, 0) == text
    assert cap_lines(text, -1) == text


def test_cap_lines_under_limit_unchanged() -> None:
    assert cap_lines("a\nb", 50) == "a\nb"
    text = "\n".join(f"line {i}" for i in range(1, 51))
    assert cap_lines(text, 50) == text


def test_cap_lines_over_limit_reports_hidden_count() -> None:
    text = "\n".join(f"line {i}" for i in range(1, 62))
    capped = cap_lines(text, 51)
    assert capped.splitlines()[-1] == "... (10 more line(s) hidden)"
    assert len(capped.splitlines()) == 52


def test_max_tool_lines_is_50() -> None:
    assert MAX_TOOL_LINES == 50


def test_visible_reasoning_lines_keeps_tail_that_fits() -> None:
    lines = [f"line {i}" for i in range(1, 31)]
    assert visible_reasoning_lines(lines, 24, 80) == lines[-22:]
    assert visible_reasoning_lines(lines, 7, 80) == lines[-5:]


def test_visible_reasoning_lines_tiny_terminal_keeps_one() -> None:
    assert visible_reasoning_lines(["a", "b", "c"], 3, 80) == ["c"]
    assert visible_reasoning_lines(["a", "b", "c"], 0, 80) == ["c"]


def test_visible_reasoning_lines_empty() -> None:
    assert visible_reasoning_lines([], 24, 80) == []


def test_visible_reasoning_lines_counts_wrapped_rows() -> None:
    """A long source line wraps onto several rows; only the tail that
    fits in rendered rows (not source lines) may be kept."""
    lines = [f"line {i}" for i in range(1, 11)] + ["x" * 200]
    # Width 80 leaves 76 cells inside the panel, so the 200-cell line
    # takes 3 rows; the height-6 budget holds 4 rows in total.
    assert visible_reasoning_lines(lines, 6, 80) == ["line 10", "x" * 200]
    # A narrower terminal wraps the same line onto more rows.
    assert visible_reasoning_lines(lines, 6, 40) == ["x" * 200]
    # At height 5 the budget (3 rows) fits the long line alone.
    assert visible_reasoning_lines(lines, 5, 80) == ["x" * 200]


def test_visible_reasoning_lines_wraps_at_word_boundaries() -> None:
    lines = ["word " * 20]
    # 100 cells of text wraps to 2 rows at 76 cells; height 4 fits
    # exactly the 2-row budget, height 3 does not.
    assert visible_reasoning_lines(lines, 4, 80) == lines
    assert visible_reasoning_lines(lines, 3, 80) == lines


def test_visible_reasoning_lines_never_exceeds_terminal_height() -> None:
    """The rendered panel must fit: no red ``...`` ellipsis fallback.

    The only exception is a single line that wraps past the whole
    budget on its own: it is kept whole (never split) and the live
    display crops it instead of ellipsizing it.
    """
    for width, height in [(80, 24), (40, 10), (40, 6), (120, 24), (80, 10)]:
        for line_len in (10, 80, 200):
            lines = [f"r{i:03d} " + "x" * (line_len - 4) for i in range(1, 101)]
            visible = visible_reasoning_lines(lines, height, width)
            console, _stream = _console(force_terminal=True, width=width, height=height)
            rendered = len(
                console.render_lines(reasoning_panel("\n".join(visible)), pad=False)
            )
            if rendered > height:
                assert visible == [lines[-1]], (width, height, line_len, visible)
            else:
                assert rendered <= height, (width, height, line_len, rendered)


def test_visible_reasoning_lines_keeps_single_overlong_line_whole() -> None:
    assert visible_reasoning_lines(["x" * 500], 6, 40) == ["x" * 500]


def test_reasoning_display_live_crops_single_overlong_line() -> None:
    """A line that alone exceeds the terminal is cropped, not ellipsized."""
    console, stream = _console(force_terminal=True, width=40, height=6)
    display = ReasoningDisplay(console)
    display.append("x" * 500)
    display.stop()
    output = stream.getvalue()
    assert "Reasoning" in output
    assert "..." not in output
    assert "\x1b[31m" not in output


def test_reasoning_display_live_never_shows_ellipsis() -> None:
    """Long reasoning must not leave a gap with red dots in the last line."""
    console, stream = _console(force_terminal=True, width=40, height=6)
    display = ReasoningDisplay(console)
    for i in range(1, 11):
        display.append(f"reasoning-{i:02d} " + "x" * 60 + "\n")
    display.stop()
    output = stream.getvalue()
    assert "reasoning-10" in output
    assert "..." not in output
    assert "\x1b[31m" not in output


def test_make_diff_shows_removals_and_additions() -> None:
    diff = make_diff("hello world\nkeep\n", "hello there\nkeep\n")
    assert "-hello world" in diff
    assert "+hello there" in diff
    assert " keep" in diff


def test_make_diff_identical_texts_is_empty() -> None:
    assert make_diff("same\n", "same\n") == ""


def test_diff_renderable_colours_lines() -> None:
    console, stream = _console(force_terminal=True, width=80)
    console.print(diff_renderable("old\n", "new\n"))
    output = stream.getvalue()
    assert "-old" in output
    assert "+new" in output
    assert "\x1b[31m" in output
    assert "\x1b[32m" in output


def test_diff_renderable_caps_lines() -> None:
    old = "\n".join(f"old {i}" for i in range(1, 61))
    new = "\n".join(f"new {i}" for i in range(1, 61))
    rendered = diff_renderable(old, new, max_lines=3)
    assert len(rendered.plain.splitlines()) == 4
    assert "... (" in rendered.plain


def test_split_shell_output_stdout_and_stderr() -> None:
    assert split_shell_output("STDOUT:\nout\n\nSTDERR:\nerr\n") == ("out\n", "err\n")


def test_split_shell_output_empty_stdout() -> None:
    assert split_shell_output("STDOUT:\n\nSTDERR:\nerr\n") == ("", "err\n")


def test_split_shell_output_without_markers() -> None:
    assert split_shell_output("just text") == ("just text", "")
    assert split_shell_output("STDOUT:\nonly stdout") == ("only stdout", "")


@pytest.mark.parametrize(
    "exists",
    [
        lambda path: path == "/.dockerenv",
        lambda path: path == "/run/.containerenv",
    ],
)
def test_is_in_docker_marker_files(exists: Callable[[str], bool]) -> None:
    assert is_in_docker(exists=exists) is True


def test_is_in_docker_container_env() -> None:
    assert is_in_docker({"container": "docker"}, exists=lambda _path: False) is True
    assert is_in_docker({"container": "Podman"}, exists=lambda _path: False) is True


def test_is_in_docker_kubernetes_env() -> None:
    env = {"KUBERNETES_SERVICE_HOST": "10.0.0.1"}
    assert is_in_docker(env, exists=lambda _path: False) is True


def test_is_in_docker_false() -> None:
    assert is_in_docker({}, exists=lambda _path: False) is False
    assert (
        is_in_docker({"container": "something-else"}, exists=lambda _path: False)
        is False
    )


def test_is_in_docker_defaults_to_os_environ(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("container", "docker")
    assert is_in_docker(exists=lambda _path: False) is True


def test_warn_if_not_in_docker_shows_banner_and_waits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def not_docker(*_args: object, **_kwargs: object) -> bool:
        return False

    monkeypatch.setattr(ui_render_module, "is_in_docker", not_docker)
    slept: list[float] = []
    console, stream = _console(width=80)
    assert warn_if_not_in_docker(console, sleep=slept.append) is True
    assert slept == [2.0]
    assert slept == [NON_DOCKER_WARNING_SECONDS]
    output = stream.getvalue()
    assert "WARNING" in output
    assert "Not running in Docker" in output
    assert "Docker" in output


def test_warn_if_not_in_docker_silent_in_docker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def in_docker(*_args: object, **_kwargs: object) -> bool:
        return True

    monkeypatch.setattr(ui_render_module, "is_in_docker", in_docker)
    slept: list[float] = []
    console, stream = _console(width=80)
    assert warn_if_not_in_docker(console, sleep=slept.append) is False
    assert slept == []
    assert stream.getvalue() == ""


def test_message_panel_is_vivid_violet() -> None:
    panel = message_panel("hello")
    assert panel.border_style == "bright_magenta"
    console, stream = _console(force_terminal=True, width=80)
    console.print(panel)
    output = stream.getvalue()
    assert "hello" in output
    assert "\x1b[95m" in output


def test_reasoning_panel_is_orange() -> None:
    panel = reasoning_panel("thinking")
    assert panel.border_style == "dark_orange"
    assert isinstance(panel.renderable, Text)
    assert panel.renderable.style == "dark_orange"
    console, stream = _console(force_terminal=True, width=80)
    console.print(panel)
    output = stream.getvalue()
    assert "\x1b[38;5;208m" in output
    assert "\x1b[91m" not in output
    assert "\x1b[33m" not in output


def test_reasoning_panel_stays_orange_on_16_colour_terminal_env() -> None:
    """A plain ``TERM=xterm`` must not turn reasoning red.

    Rich's ``color_system="auto"`` detects plain ``TERM=xterm`` as the
    16-colour ``standard`` system, downgrading ``dark_orange`` to
    bright red (``91``).
    """
    stream = StringIO()
    console = make_console(
        file=stream,
        force_terminal=True,
        width=80,
        _environ={"TERM": "xterm"},
    )
    assert console.color_system == "256"
    console.print(reasoning_panel("thinking"))
    output = stream.getvalue()
    assert "\x1b[38;5;208m" in output
    assert "\x1b[91m" not in output


def test_make_console_forces_256_colour() -> None:
    console = make_console()
    assert console.color_system == "256"
    stream = StringIO()
    console = make_console(file=stream, width=80)
    console.print(Text("thinking", style="dark_orange"))
    output = stream.getvalue()
    assert "\x1b[38;5;208m" in output
    assert "\x1b[91m" not in output


def test_tool_panel_is_white() -> None:
    panel = tool_panel("title", "body")
    assert panel.border_style == "white"


def test_guard_panel_is_red() -> None:
    """Interventions must be evident: red border and red text."""
    panel = guard_panel("Loop detected: repeated action")
    assert panel.border_style == "red"
    assert isinstance(panel.renderable, Text)
    assert panel.renderable.style == "bold red"
    console, stream = _console(force_terminal=True, width=80)
    console.print(panel)
    output = stream.getvalue()
    assert "Loop detected" in output
    assert "repeated action" in output
    assert "\x1b[31m" in output


def test_guard_panel_custom_title() -> None:
    panel = guard_panel("boom", title="Loop detected: oscillation")
    assert panel.title == "Loop detected: oscillation"


def test_error_panel_is_red() -> None:
    """Fatal errors must be evident: red border and bold-red text."""
    panel = error_panel("No task given")
    assert panel.border_style == "red"
    assert isinstance(panel.renderable, Text)
    assert panel.renderable.style == "bold red"
    assert panel.title == "Error"
    assert error_panel("boom", title="Custom").title == "Custom"
    console, stream = _console(force_terminal=True, width=80)
    console.print(panel)
    output = stream.getvalue()
    assert "No task given" in output
    assert "\x1b[31m" in output


def test_warning_panel_is_yellow() -> None:
    panel = warning_panel("truncated")
    assert panel.border_style == "yellow"
    assert isinstance(panel.renderable, Text)
    assert panel.renderable.style == "bold yellow"
    assert panel.title == "Tool output truncated"
    assert warning_panel("x", title="Custom").title == "Custom"


def test_render_tool_result_warns_on_truncated_output() -> None:
    console, stream = _console(force_terminal=True, width=80)
    render_tool_result(
        console,
        "run_shell",
        {"command": "yes"},
        "exit code: 0\nSTDOUT:\nx\n[output truncated by the harness: the "
        "original output was 999 tokens (limit: 16384 tokens); the "
        "remainder was dropped.]",
    )
    output = stream.getvalue()
    assert "Tool output truncated" in output
    assert "run_shell output exceeded the token limit" in output


def test_render_tool_result_no_warning_for_normal_output() -> None:
    console, stream = _console(width=80)
    render_tool_result(
        console,
        "run_shell",
        {"command": "echo hi"},
        "exit code: 0\nSTDOUT:\nhi\n\nSTDERR:\n",
    )
    assert "Tool output truncated" not in stream.getvalue()


@pytest.mark.parametrize(
    ("used", "limit", "expected"),
    [
        (None, None, "context: unknown"),
        (None, 128000, "context: ?/128000"),
        (1234, None, "context: 1234/?"),
        (1234, 0, "context: 1234/?"),
        (250, 1000, "context: 250/1000 (25.0%)"),
        (1500, 1000, "context: 1500/1000 (150.0%)"),
    ],
)
def test_format_context_usage(
    used: int | None,
    limit: int | None,
    expected: str,
) -> None:
    assert format_context_usage(used, limit) == expected


def test_format_step_header() -> None:
    assert format_step_header(3, 250, 1000) == "Step 3 · context: 250/1000 (25.0%)"
    assert format_step_header(1) == "Step 1 · context: unknown"


def test_elapsed_spinner_shows_label_and_elapsed() -> None:
    console, stream = _console(width=80)
    with elapsed_spinner(console, "Waiting for the model…"):
        time.sleep(0.01)
    output = stream.getvalue()
    assert "Waiting for the model…" in output
    assert "0.0s" in output
    assert "0:00:00" not in output


def test_elapsed_spinner_counts_up_while_block_runs() -> None:
    """On a terminal the displayed seconds must advance, not stick at 0.0s."""
    console, stream = _console(force_terminal=True, width=80)
    with elapsed_spinner(console, "Waiting for the model…"):
        time.sleep(1.25)
    output = stream.getvalue()
    elapsed = [float(value) for value in re.findall(r"(\d+\.\d)s", output)]
    assert elapsed, "spinner never rendered"
    assert elapsed == sorted(elapsed)
    assert elapsed[-1] >= 1.0
    assert "0:00:00" not in output
    # Without a budget there is no remaining-time part.
    assert "/ " not in output


def test_elapsed_spinner_shows_remaining_time_until_step_exhaustion() -> None:
    """With a total, the timer counts down the step budget alongside elapsed."""
    console, stream = _console(force_terminal=True, width=80)
    with elapsed_spinner(console, "Waiting for the model…", total=3600.0):
        time.sleep(1.25)
    output = stream.getvalue()
    pairs = [
        (float(elapsed), float(remaining))
        for elapsed, remaining in re.findall(r"(\d+\.\d)s / (\d+\.\d)s", output)
    ]
    assert pairs, "spinner never rendered a remaining time"
    assert [elapsed for elapsed, _remaining in pairs] == sorted(
        elapsed for elapsed, _remaining in pairs
    )
    assert [remaining for _elapsed, remaining in pairs] == sorted(
        (remaining for _elapsed, remaining in pairs), reverse=True
    )
    assert pairs[-1][0] >= 1.0
    assert pairs[-1][1] <= 3599.0
    assert all(abs(elapsed + remaining - 3600.0) <= 0.2 for elapsed, remaining in pairs)
    # The timer is rendered in the reasoning panel's vivid orange.
    assert "\x1b[38;5;208m" in output
    assert "\x1b[33m" not in output


def test_elapsed_spinner_zero_total_shows_only_elapsed() -> None:
    console, stream = _console(width=80)
    with elapsed_spinner(console, "Waiting for the model…", total=0.0):
        time.sleep(0.01)
    output = stream.getvalue()
    assert "0.0s" in output
    assert "/ " not in output


@pytest.mark.parametrize(
    ("elapsed", "expected"),
    [
        (None, "0.0s"),
        (0.0, "0.0s"),
        (0.04, "0.0s"),
        (0.05, "0.1s"),
        (3.24, "3.2s"),
        (61.5, "61.5s"),
        (-1.0, "0.0s"),
    ],
)
def test_format_elapsed_seconds(elapsed: float | None, expected: str) -> None:
    assert format_elapsed_seconds(elapsed) == expected


def test_elapsed_seconds_column_renders_live_and_finished_tasks() -> None:
    def _task(*, start: float | None, now: float, total: float | None = None) -> Task:
        task = Task(
            id=TaskID(0),
            description="waiting",
            total=total,
            completed=0,
            _get_time=lambda: now,
        )
        task.start_time = start
        return task

    column = ElapsedSecondsColumn()
    rendered = column.render(_task(start=0.0, now=3.24))
    assert rendered.plain == "3.2s"
    # The timer uses the reasoning panel's vivid orange, not Rich's
    # default yellow ``progress.elapsed`` style.
    assert rendered.style == "dark_orange"
    # A finished task freezes on its finished_time, not the live clock.
    finished = _task(start=0.0, now=9.9)
    finished.finished_time = 2.34
    assert column.render(finished).plain == "2.3s"
    assert column.render(_task(start=None, now=9.9)).plain == "0.0s"
    # A bounded task also shows the time left in its budget.
    assert column.render(_task(start=0.0, now=50.7, total=3600.0)).plain == (
        "50.7s / 3549.3s"
    )
    finished_bounded = _task(start=0.0, now=9.9, total=3600.0)
    finished_bounded.finished_time = 2.34
    assert column.render(finished_bounded).plain == "2.3s / 3597.7s"
    # A zero total is not a budget: only the elapsed time is shown.
    assert column.render(_task(start=0.0, now=3.24, total=0.0)).plain == "3.2s"


@pytest.mark.parametrize(
    ("elapsed", "total", "expected"),
    [
        (None, 3600.0, "0.0s / 3600.0s"),
        (50.7, 3600.0, "50.7s / 3549.3s"),
        (3600.0, 3600.0, "3600.0s / 0.0s"),
        (4000.0, 3600.0, "4000.0s / 0.0s"),
        (-1.0, 100.0, "0.0s / 100.0s"),
        (3.24, None, "3.2s"),
        (3.24, 0.0, "3.2s"),
        (3.24, -5.0, "3.2s"),
    ],
)
def test_format_elapsed_seconds_with_remaining(
    elapsed: float | None, total: float | None, expected: str
) -> None:
    assert format_elapsed_seconds_with_remaining(elapsed, total) == expected


def test_reasoning_display_batch_mode_prints_once_on_stop() -> None:
    console, stream = _console(width=80)
    display = ReasoningDisplay(console)
    display.append("Hel")
    display.append("lo\nworld")
    display.append("")
    display.stop()
    output = stream.getvalue()
    assert "Hello" in output
    assert "world" in output
    assert "Reasoning" in output
    assert output.count("Reasoning") == 1


def test_reasoning_display_stop_without_buffer_prints_nothing() -> None:
    console, stream = _console(width=80)
    display = ReasoningDisplay(console)
    display.stop()
    assert stream.getvalue() == ""


def test_reasoning_display_live_shows_only_latest_lines() -> None:
    console, stream = _console(force_terminal=True, width=40, height=6)
    display = ReasoningDisplay(console)
    display.append("\n".join(f"reasoning-{i:02d}" for i in range(1, 11)))
    display.stop()
    output = stream.getvalue()
    assert "reasoning-09" in output
    assert "reasoning-10" in output
    assert "reasoning-01" not in output


def test_reasoning_display_live_shows_nothing_until_first_text() -> None:
    """No panel (and no placeholder) before the model sends reasoning."""
    console, stream = _console(force_terminal=True, width=40, height=10)
    display = ReasoningDisplay(console)
    display.append("")
    display.stop()
    assert stream.getvalue() == ""


def test_reasoning_display_live_starts_on_first_text() -> None:
    """The panel appears once reasoning arrives, not before."""
    console, stream = _console(force_terminal=True, width=40, height=10)
    display = ReasoningDisplay(console)
    display.append("thinking")
    display.append(" more")
    display.stop()
    output = stream.getvalue()
    assert "Reasoning" in output
    assert "thinking more" in output
    assert "…" not in output


def test_render_tool_call_white_panel_with_args() -> None:
    console, stream = _console(width=80)
    render_tool_call(console, "run_shell", {"command": "echo hi"}, step=2)
    output = stream.getvalue()
    assert "Step 2 · run_shell" in output
    assert '"command": "echo hi"' in output


def test_render_tool_result_run_shell_colours_stdout_and_stderr() -> None:
    console, stream = _console(force_terminal=True, width=80)
    render_tool_result(
        console,
        "run_shell",
        {"command": "x"},
        "STDOUT:\nout\n\nSTDERR:\nerr\n",
    )
    output = stream.getvalue()
    assert "STDOUT:" in output
    assert "STDERR:" in output
    assert "out" in output
    assert "err" in output
    assert "\x1b[32m" in output
    assert "\x1b[31m" in output


def test_render_tool_result_run_shell_no_output() -> None:
    console, stream = _console(width=80)
    render_tool_result(console, "run_shell", {}, "STDOUT:\n\nSTDERR:\n")
    assert "(no output)" in stream.getvalue()


def test_render_tool_result_run_shell_caps_each_stream() -> None:
    stdout = "\n".join(f"out {i}" for i in range(1, 61))
    stderr = "\n".join(f"err {i}" for i in range(1, 61))
    console, stream = _console(width=80)
    render_tool_result(
        console,
        "run_shell",
        {},
        f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}",
    )
    output = stream.getvalue()
    assert "out 50" in output
    assert "out 51" not in output
    assert "err 50" in output
    assert "err 51" not in output
    assert "(10 more line(s) hidden)" in output


def test_render_tool_result_error_is_red() -> None:
    console, stream = _console(force_terminal=True, width=80)
    render_tool_result(console, "run_shell", {}, "Error executing run_shell: boom")
    output = stream.getvalue()
    assert "boom" in output
    assert "\x1b[31m" in output


def test_render_tool_result_unknown_tool() -> None:
    console, stream = _console(width=80)
    render_tool_result(console, "nope", {}, "Unknown tool: nope")
    assert "Unknown tool: nope" in stream.getvalue()


def test_render_tool_result_read_file_caps_content() -> None:
    result = "\n".join(f"{i}: line {i}" for i in range(1, 61))
    console, stream = _console(width=80)
    render_tool_result(console, "read_file", {"path": "a.txt"}, result)
    output = stream.getvalue()
    assert "50: line 50" in output
    assert "51: line 51" not in output
    assert "(10 more line(s) hidden)" in output


def test_render_tool_result_read_file_max_lines_zero_shows_all() -> None:
    result = "\n".join(f"{i}: line {i}" for i in range(1, 61))
    console, stream = _console(width=80)
    render_tool_result(console, "read_file", {"path": "a.txt"}, result, max_lines=0)
    assert "60: line 60" in stream.getvalue()


def test_render_tool_result_write_file_shows_capped_content() -> None:
    content = "\n".join(f"written {i}" for i in range(1, 61))
    console, stream = _console(width=80)
    render_tool_result(
        console,
        "write_file",
        {"path": "a.txt", "content": content},
        "Created a.txt (60 characters).",
    )
    output = stream.getvalue()
    assert "Created a.txt" in output
    assert "written 50" in output
    assert "written 51" not in output


def test_render_tool_result_write_file_without_content_shows_result() -> None:
    console, stream = _console(width=80)
    render_tool_result(
        console,
        "write_file",
        {"path": "a.txt"},
        "Created a.txt (1 characters).",
    )
    assert "Created a.txt" in stream.getvalue()


def test_render_tool_result_edit_file_shows_diff() -> None:
    console, stream = _console(width=80)
    render_tool_result(
        console,
        "edit_file",
        {"path": "a.txt", "old_text": "hello world", "new_text": "hello there"},
        "Edited a.txt: replaced 1 occurrence.",
    )
    output = stream.getvalue()
    assert "Edited a.txt" in output
    assert "-hello world" in output
    assert "+hello there" in output


def test_render_tool_result_edit_file_aliases_and_fallback() -> None:
    console, stream = _console(width=80)
    render_tool_result(
        console,
        "edit_file",
        {"path": "a.txt", "old_str": "a", "new_str": "b"},
        "Edited a.txt: replaced 1 occurrence.",
    )
    output = stream.getvalue()
    assert "-a" in output
    assert "+b" in output
    assert "Edited a.txt" in output
    # Without old/new text the result is shown capped instead of a diff.
    console, stream = _console(width=80)
    render_tool_result(
        console,
        "edit_file",
        {"path": "a.txt"},
        "Edited a.txt: replaced 1 occurrence.",
    )
    assert "Edited a.txt" in stream.getvalue()


def test_render_tool_result_other_tool() -> None:
    console, stream = _console(width=80)
    render_tool_result(console, "custom", {}, "custom output")
    assert "custom output" in stream.getvalue()


def test_execute_tool_result_is_not_capped_for_the_model(tmp_path: Path) -> None:
    """Display capping must not truncate what the model receives."""
    path = tmp_path / "big.txt"
    path.write_text(
        "".join(f"line {i}\n" for i in range(1, 61)),
        encoding="utf-8",
    )
    result = execute_tool("read_file", {"path": str(path)})
    assert len(result.splitlines()) == 60


def test_compaction_panel_is_blue() -> None:
    panel = compaction_panel("Original prompt:\n\nx\n\nCompaction summary:\n\ny")
    assert panel.border_style == "blue"
    assert isinstance(panel.renderable, Text)
    assert panel.renderable.style == "bold blue"
    assert panel.title == "Context compaction"
    assert compaction_panel("x", title="Custom").title == "Custom"
    console, stream = _console()
    console.print(panel)
    assert "Original prompt" in stream.getvalue()
