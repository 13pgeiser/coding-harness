"""Tests for the ``main``/``tool``/``ui`` compatibility facades.

The implementations live in focused submodules; the old module names
must keep re-exporting the very same objects (tests and downstream
imports patch/call through them).
"""

from __future__ import annotations

from coding_harness import main as main_module
from coding_harness import tool as tool_module
from coding_harness import ui as ui_module
from coding_harness.agent import run_agent
from coding_harness.cli import main, parse_args
from coding_harness.client import resolve_context_limit, resolve_model
from coding_harness.config import (
    AGENTS_MD_FILE,
    DEFAULT_BASE_URL,
    INIT_PROMPT,
    RETRY_DELAYS,
)
from coding_harness.dispatch import execute_tool
from coding_harness.files import edit_file, read_file, write_file
from coding_harness.shell import run_shell
from coding_harness.tokens import count_tokens, truncate_tool_output
from coding_harness.tool_defs import tools
from coding_harness.ui_panels import make_console, message_panel
from coding_harness.ui_reasoning import ReasoningDisplay, elapsed_spinner
from coding_harness.ui_render import is_in_docker, render_tool_result


def test_main_facade_reexports() -> None:
    assert main_module.main is main
    assert main_module.parse_args is parse_args
    assert main_module.run_agent is run_agent
    assert main_module.resolve_model is resolve_model
    assert main_module.resolve_context_limit is resolve_context_limit
    assert main_module.DEFAULT_BASE_URL == DEFAULT_BASE_URL
    assert main_module.RETRY_DELAYS == RETRY_DELAYS
    assert main_module.AGENTS_MD_FILE == AGENTS_MD_FILE == "AGENTS.md"
    assert main_module.INIT_PROMPT == INIT_PROMPT
    assert main_module.tools is tools
    assert main_module.execute_tool is execute_tool


def test_tool_facade_reexports() -> None:
    assert tool_module.execute_tool is execute_tool
    assert tool_module.read_file is read_file
    assert tool_module.write_file is write_file
    assert tool_module.edit_file is edit_file
    assert tool_module.run_shell is run_shell
    assert tool_module.count_tokens is count_tokens
    assert tool_module.truncate_tool_output is truncate_tool_output
    assert tool_module.tools is tools


def test_ui_facade_reexports() -> None:
    assert ui_module.make_console is make_console
    assert ui_module.message_panel is message_panel
    assert ui_module.ReasoningDisplay is ReasoningDisplay
    assert ui_module.elapsed_spinner is elapsed_spinner
    assert ui_module.is_in_docker is is_in_docker
    assert ui_module.render_tool_result is render_tool_result
