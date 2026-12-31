"""Command-line entry point: parse args, build the prompt, start the loop.

The task source is decided before any client/model work: ``--init``
wins (asking the model to create or update ``AGENTS.md``; it cannot be
combined with ``--prompt`` and suppresses the ``TASK.md`` instruction,
even if ``TASK.md`` exists), then an explicit ``--prompt`` wins over
``TASK.md`` as well; without either, a ``TASK.md`` file in the current
directory selects the default task; with none of the three the harness
prints a red error panel and returns 1 before contacting the proxy.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING, cast

from openai import OpenAI

from .agent import run_agent
from .client import resolve_context_limit, resolve_model
from .config import (
    AGENTS_MD_FILE,
    DEFAULT_BASE_URL,
    DEFAULT_REASONING_EFFORT,
    DEFAULT_STEP_TIMEOUT,
    INIT_PROMPT,
    REASONING_EFFORTS,
    TASK_MD_FILE,
)
from .session import DEFAULT_SESSION_FILE, SessionStore, replay_events
from .tool_defs import SHELL_TIMEOUT_SECONDS, tool_names
from .ui_panels import error_panel, make_console
from .ui_render import warn_if_not_in_docker

if TYPE_CHECKING:
    from collections.abc import Callable

    from openai.types.chat import ChatCompletionMessageParam
    from rich.console import Console

    from .client import _ChatClient

__all__ = ["main", "parse_args"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Minimal coding harness.")
    parser.add_argument(
        "--base-url",
        "--base_url",
        dest="base_url",
        default=DEFAULT_BASE_URL,
        help=f"Base URL of the OpenAI-compatible proxy (default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--model",
        dest="model",
        default=None,
        help="Model to use. If not given, the first model provided by the "
        "proxy (via GET /models) is used.",
    )
    parser.add_argument(
        "--step-timeout",
        "--step_timeout",
        dest="step_timeout",
        type=float,
        default=DEFAULT_STEP_TIMEOUT,
        help="Seconds allowed for one agent step (model request plus stream "
        f"consumption, or one tool execution) before it is cancelled "
        f"(default: {DEFAULT_STEP_TIMEOUT:g}). 0 disables the timeout.",
    )
    parser.add_argument(
        "--reasoning-effort",
        dest="reasoning_effort",
        choices=REASONING_EFFORTS,
        default=DEFAULT_REASONING_EFFORT,
        help="Reasoning effort sent as ``reasoning_effort`` with every "
        f"agent request (default: {DEFAULT_REASONING_EFFORT}).",
    )
    task_group = parser.add_mutually_exclusive_group()
    task_group.add_argument(
        "--prompt",
        dest="prompt",
        default=None,
        help="Task prompt to run. If given, it is used as the task and "
        "the 'Implement TASK.md if it exists.' instruction is not "
        "added. Without --prompt or --init, a TASK.md file in the "
        "current directory selects that default task; with neither, "
        "the harness stops with an error.",
    )
    task_group.add_argument(
        "--init",
        action="store_true",
        dest="init",
        default=False,
        help="Ask the model to create or update AGENTS.md in the "
        "current directory. Cannot be combined with --prompt, and "
        "suppresses the 'Implement TASK.md if it exists.' "
        "instruction even if TASK.md exists.",
    )
    parser.add_argument(
        "--session",
        "--session-file",
        dest="session_file",
        default=None,
        help="Session event log to resume from / record into. Defaults to "
        f"'{DEFAULT_SESSION_FILE}' when a session file exists in the "
        "current directory (the user is asked whether to resume it); "
        "pass an explicit path to always record. The file is deleted on "
        "clean exit and left behind after a crash for the next start.",
    )
    return parser.parse_args(argv)


def _prompt_resume(
    path: Path,
    *,
    input_fn: Callable[[str], str] | None = None,
) -> bool:
    """Ask whether to resume an existing session file; default is no.

    ``input_fn`` defaults to the builtin ``input`` resolved at call
    time (so tests can monkeypatch ``builtins.input``). ``EOFError``
    (e.g. piped stdin) counts as declining; ``KeyboardInterrupt``
    propagates, leaving the session file untouched.
    """
    prompt_fn = input_fn if input_fn is not None else input
    try:
        answer = prompt_fn(f"Found existing session file {path}. Resume? [y/N] ")
    except EOFError:
        return False
    return answer.strip().lower() in {"y", "yes"}


def main(
    argv: list[str] | None = None,
    *,
    console: Console | None = None,
    input_fn: Callable[[str], str] | None = None,
    session_file: str | Path | None = None,
) -> int:
    """Run the harness: resolve the model and start the agent loop.

    The task comes from ``--init`` when given (``INIT_PROMPT`` appended
    to the system prompt, asking the model to create or update
    ``AGENTS.md``), else from ``--prompt`` when given (appended to the
    system prompt, replacing the default task); otherwise a
    ``TASK.md`` file in the current directory appends ``Implement
    TASK.md if it exists.`` to the system prompt. ``--init`` and
    ``--prompt`` are mutually exclusive; with none of the three, the
    harness prints a red error panel and returns 1 before contacting
    the proxy.

    The session event log (``--session`` path, default
    ``session.jsonl``) is recorded into during the run. If the file
    already exists when the harness starts, the user is asked whether
    to resume from it; a resumed run replays the recorded exchanges
    instead of starting fresh. The file is deleted on clean exit; a
    crash, Ctrl-C or SIGTERM leaves it behind for the next start.
    """
    args = parse_args(argv)
    if console is None:
        console = make_console()
    # The task source is decided before any client/model work:
    # --init wins (and suppresses the TASK.md instruction, even if
    # TASK.md exists), then an explicit --prompt wins over TASK.md
    # as well; otherwise a TASK.md file in the current directory
    # selects the default task; with none of the three the run stops
    # with a red error instead of starting with no task.
    if not args.init and args.prompt is None and not Path(TASK_MD_FILE).is_file():
        console.print(
            error_panel(
                "No task given: pass --prompt, use --init, or create "
                "a TASK.md file in the current directory.",
            ),
        )
        return 1
    warn_if_not_in_docker(console)
    client = OpenAI(
        base_url=args.base_url,
        api_key="ignored-locally",
    )
    try:
        model = resolve_model(client, args.model)
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    context_limit = resolve_context_limit(client, model)
    console.print(f"Using model: {model} (base_url: {args.base_url})")
    prompt = (
        f"You are {model}, an expert senior software engineer.\n"
        "Your goal is to provide accurate, production-ready code and "
        "concise technical guidance.\n"
        f"Current directory: {Path.cwd()}\n"
    )
    prompt += f"You can use the following tools: {', '.join(tool_names())}\n"
    prompt += (
        f"run_shell commands time out after {SHELL_TIMEOUT_SECONDS}s and are "
        "killed (whole process group, SIGKILL); partial output and the exit "
        "code are still reported, so keep commands bounded and prefer "
        "non-interactive, terminating commands.\n"
    )
    prompt += f"Read {AGENTS_MD_FILE} if it exists.\n"
    if args.init:
        # --init replaces the default task: ask the model to create
        # or update AGENTS.md, even if TASK.md exists.
        prompt += INIT_PROMPT + "\n"
    elif args.prompt is None:
        # Checked above: TASK.md exists in the current directory.
        prompt += "Implement TASK.md if it exists.\n"
    else:
        # --prompt replaces the default task: append it verbatim,
        # ensuring it is a complete line of its own.
        prompt += args.prompt
        if not prompt.endswith("\n"):
            prompt += "\n"
    console.print(prompt)
    session_path = Path(session_file or args.session_file or DEFAULT_SESSION_FILE)
    session = SessionStore(session_path)
    resume = False
    initial_messages: list[ChatCompletionMessageParam] | None = None
    if session.exists:
        resume = _prompt_resume(session_path, input_fn=input_fn)
        if resume:
            initial_messages = replay_events(session.events)
            console.print(
                f"Resuming session from {session_path} "
                f"({len(initial_messages)} message(s) replayed).",
            )
        else:
            session.delete()
    run_agent(
        cast("_ChatClient", client),
        model,
        prompt,
        step_timeout=args.step_timeout,
        console=console,
        context_limit=context_limit,
        session=session,
        initial_messages=initial_messages,
        resume=resume,
        reasoning_effort=args.reasoning_effort,
    )
    # Clean exit: the session log is no longer needed. An exception
    # (crash, Ctrl-C, SIGTERM) skips this, leaving the file behind.
    session.delete()
    return 0
