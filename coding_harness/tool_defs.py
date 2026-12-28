"""Advertised tool schemas and shared tool constants.

The schemas are what the agent loop advertises to the model; the
implementations live in :mod:`coding_harness.files`,
:mod:`coding_harness.shell` and :mod:`coding_harness.tokens`, and
dispatch lives in :mod:`coding_harness.dispatch`. This module only
defines the schemas and the constants they share.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletionToolUnionParam

__all__ = [
    "MAX_READ_LINES",
    "MAX_TOOL_TOKENS",
    "SHELL_TIMEOUT_SECONDS",
    "TRUNCATION_MARKER",
    "ToolError",
    "tool_names",
    "tools",
]
#: Maximum number of lines a single ``read_file`` call may return.
MAX_READ_LINES = 2000
#: Maximum number of tokens a single tool result may carry into the
#: conversation. Larger results are truncated (see
#: :func:`truncate_tool_output`) so one runaway command cannot flood
#: the context.
MAX_TOOL_TOKENS = 16384
#: Seconds a ``run_shell`` command may run before its whole process
#: group is killed (SIGKILL) and the partial output is reported.
SHELL_TIMEOUT_SECONDS = 240
#: Marker prefix in the notice appended to a truncated tool result.
TRUNCATION_MARKER = "[output truncated"


class ToolError(ValueError):
    """A tool operation that cannot be performed (bad input or I/O error)."""


# 1. Define the tools the agent can use.
tools: list[ChatCompletionToolUnionParam] = [
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": (
                "Execute a shell command (e.g., run python scripts, pytest, ls, git). "
                f"Commands run in their own process group and are killed (SIGKILL, "
                f"whole group) after {SHELL_TIMEOUT_SECONDS}s; partial output and "
                "the exit code are still reported. Output is truncated to "
                f"{MAX_TOOL_TOKENS} tokens."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to run",
                    },
                    "timeout": {
                        "type": "number",
                        "description": (
                            "Optional per-call timeout in seconds "
                            f"(default: {SHELL_TIMEOUT_SECONDS})."
                        ),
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
