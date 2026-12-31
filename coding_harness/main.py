"""Minimal coding harness: an agent loop over an OpenAI-compatible API.

Compatibility facade: the implementation now lives in
:mod:`coding_harness.cli` (``main``/``parse_args``),
:mod:`coding_harness.agent` (the loop), :mod:`coding_harness.requests`
(model requests), :mod:`coding_harness.streaming` (response parsing),
:mod:`coding_harness.client` (model resolution) and
:mod:`coding_harness.config` (CLI constants). Everything the old
single module exported is re-exported here unchanged.
"""

from __future__ import annotations

import sys

from .agent import run_agent
from .cli import main, parse_args
from .client import resolve_context_limit, resolve_model
from .compaction import (
    COMPACTION_MIN_REMAINING,
    COMPACTION_RATIO,
    KEEP_RECENT_MESSAGES,
)
from .config import (
    AGENTS_MD_FILE,
    DEFAULT_BASE_URL,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_STEP_TIMEOUT,
    INIT_PROMPT,
    REASONING_EFFORTS,
    RETRY_DELAYS,
    TASK_MD_FILE,
)
from .dispatch import execute_tool
from .guard import LoopDetection, LoopGuard
from .session import DEFAULT_SESSION_FILE, SessionStore
from .timeouts import StepTimeoutError, run_with_timeout
from .tool_defs import tool_names, tools
from .ui_panels import MAX_TOOL_LINES

__all__ = [
    "AGENTS_MD_FILE",
    "COMPACTION_MIN_REMAINING",
    "COMPACTION_RATIO",
    "DEFAULT_BASE_URL",
    "DEFAULT_REASONING_EFFORT",
    "DEFAULT_SESSION_FILE",
    "DEFAULT_STEP_TIMEOUT",
    "INIT_PROMPT",
    "KEEP_RECENT_MESSAGES",
    "MAX_TOOL_LINES",
    "REASONING_EFFORTS",
    "RETRY_DELAYS",
    "TASK_MD_FILE",
    "LoopDetection",
    "LoopGuard",
    "SessionStore",
    "StepTimeoutError",
    "execute_tool",
    "main",
    "parse_args",
    "resolve_context_limit",
    "resolve_model",
    "run_agent",
    "run_with_timeout",
    "tool_names",
    "tools",
]

if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
