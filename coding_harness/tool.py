"""Tools the agent can use: shell execution and file access.

Compatibility facade: the implementations now live in
:mod:`coding_harness.tool_defs` (advertised schemas),
:mod:`coding_harness.tool_args` (argument validation),
:mod:`coding_harness.files` (``read_file``/``write_file``/``edit_file``),
:mod:`coding_harness.shell` (``run_shell``),
:mod:`coding_harness.tokens` (token counting/truncation) and
:mod:`coding_harness.dispatch` (``execute_tool``). Everything the old
single module exported is re-exported here unchanged.
"""

from __future__ import annotations

from .dispatch import execute_tool
from .files import edit_file, read_file, write_file
from .shell import run_shell
from .tokens import count_tokens, is_truncated_output, truncate_tool_output
from .tool_defs import (
    MAX_READ_LINES,
    MAX_TOOL_TOKENS,
    SHELL_TIMEOUT_SECONDS,
    TRUNCATION_MARKER,
    ToolError,
    tool_names,
    tools,
)

__all__ = [
    "MAX_READ_LINES",
    "MAX_TOOL_TOKENS",
    "SHELL_TIMEOUT_SECONDS",
    "TRUNCATION_MARKER",
    "ToolError",
    "count_tokens",
    "edit_file",
    "execute_tool",
    "is_truncated_output",
    "read_file",
    "run_shell",
    "tool_names",
    "tools",
    "truncate_tool_output",
    "write_file",
]
