"""Rich-based terminal UI for the coding harness.

Compatibility facade: the implementation now lives in
:mod:`coding_harness.ui_panels` (panels/formatting/diffs),
:mod:`coding_harness.ui_reasoning` (live reasoning + spinners) and
:mod:`coding_harness.ui_render` (tool-call rendering and the
not-in-Docker banner). Everything the old single module exported is
re-exported here unchanged.
"""

from __future__ import annotations

from .ui_panels import (
    MAX_TOOL_LINES,
    cap_lines,
    compaction_panel,
    diff_renderable,
    error_panel,
    format_context_usage,
    format_elapsed_seconds,
    format_elapsed_seconds_with_remaining,
    format_step_header,
    guard_panel,
    make_console,
    make_diff,
    message_panel,
    reasoning_panel,
    tool_panel,
    warning_panel,
)
from .ui_reasoning import (
    ElapsedSecondsColumn,
    ReasoningDisplay,
    elapsed_spinner,
    visible_reasoning_lines,
)
from .ui_render import (
    NON_DOCKER_WARNING_SECONDS,
    is_in_docker,
    render_tool_call,
    render_tool_result,
    split_shell_output,
    warn_if_not_in_docker,
)

__all__ = [
    "MAX_TOOL_LINES",
    "NON_DOCKER_WARNING_SECONDS",
    "ElapsedSecondsColumn",
    "ReasoningDisplay",
    "cap_lines",
    "compaction_panel",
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
