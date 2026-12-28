"""Shared configuration constants for the harness CLI and agent loop."""

from __future__ import annotations

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_REASONING_EFFORT",
    "DEFAULT_STEP_TIMEOUT",
    "REASONING_EFFORTS",
    "RETRY_DELAYS",
    "TASK_MD_FILE",
]
#: Task file in the current directory: without ``--prompt``, its
#: presence selects the default task (``Implement TASK.md if it
#: exists.`` appended to the system prompt); without either, the
#: harness stops with an error.
TASK_MD_FILE = "TASK.md"
DEFAULT_BASE_URL = "http://localhost:9931/v1"
#: Default cap (seconds) on one agent step: the model request (plus
#: stream consumption) or the tool execution. A step exceeding it is
#: abandoned and reported instead of hanging the run forever.
DEFAULT_STEP_TIMEOUT = 3600.0
#: Reasoning efforts accepted by ``--reasoning-effort``, in increasing
#: order: the ``reasoning_effort`` parameter of the chat-completions
#: request (OpenAI's ``ReasoningEffort`` literal).
REASONING_EFFORTS = ("low", "medium", "high", "xhigh")
#: Default reasoning effort: the one OpenAI-compatible proxies accept
#: most widely (``high``).
DEFAULT_REASONING_EFFORT = "high"
#: Back-off delays (seconds) between retries of a transient model
#: request failure: the first retry waits 5s, then 15s, 60s, 240s.
RETRY_DELAYS = (5.0, 15.0, 60.0, 240.0)
