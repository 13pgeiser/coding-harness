"""Shared configuration constants for the harness CLI and agent loop."""

from __future__ import annotations

__all__ = [
    "AGENTS_MD_FILE",
    "DEFAULT_BASE_URL",
    "DEFAULT_REASONING_EFFORT",
    "DEFAULT_STEP_TIMEOUT",
    "INIT_PROMPT",
    "REASONING_EFFORTS",
    "RETRY_DELAYS",
    "TASK_MD_FILE",
]
#: Task file in the current directory: without ``--prompt`` or
#: ``--init``, its presence selects the default task (``Implement
#: TASK.md if it exists.`` appended to the system prompt); without
#: any of the three, the harness stops with an error.
TASK_MD_FILE = "TASK.md"
#: Guidance file in the current directory that ``--init`` asks the
#: model to create or update.
AGENTS_MD_FILE = "AGENTS.md"
#: Task appended to the system prompt when ``--init`` is given:
#: create or refresh ``AGENTS.md`` from the current repository.
INIT_PROMPT = (
    "Create or update AGENTS.md in the current directory, improving it "
    "in place if it already exists: preserve verified guidance, cut "
    "fluff, and reconcile it with the current code. Investigate the "
    "highest-value sources first -- README, manifests, "
    "workspace/lockfiles, build/test/lint/typecheck config, CI and "
    "pre-commit config, existing instruction files, and repo-local "
    "tool config -- and only if still unclear read a few "
    "representative files showing how the system is wired; trust "
    "executable config over prose docs. Keep only facts an agent "
    "would otherwise miss -- exact and non-obvious commands "
    "(including single-test/focused verification and required "
    "ordering), package/monorepo boundaries and real entrypoints, "
    "toolchain quirks (codegen, migrations, artifacts, env "
    "loading), test prerequisites and quirks, and constraints worth "
    "carrying over from existing instruction files. Omit generic "
    "advice, tutorials, exhaustive trees, obvious conventions, "
    "unverifiable claims, and content better placed elsewhere; "
    "when in doubt, omit. Short sections and bullets; scale length "
    "to repo complexity."
)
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
