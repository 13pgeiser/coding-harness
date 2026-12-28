"""The ``run_shell`` tool: shell execution in its own process group.

Commands run with ``start_new_session`` so a timeout SIGKILLs the
whole process group (no dangling children) and partial output is
still reported together with the exit code.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess

from .tool_args import require_string
from .tool_defs import SHELL_TIMEOUT_SECONDS, ToolError

__all__ = ["run_shell"]


def _kill_process_group(proc: subprocess.Popen[str]) -> None:
    """SIGKILL ``proc``'s whole process group, tolerating a raced exit."""
    with contextlib.suppress(OSError, ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)


def _collect_timeout_result(
    proc: subprocess.Popen[str],
    *,
    timeout: float | None,
) -> str:
    """Kill the process group and build the timeout result from partial output.

    Output written before the timeout is preserved; a process that
    exited just before the deadline keeps its exit code. If the pipes
    still block after the kill, output is captured with the pipes
    closed instead of hanging forever.
    """
    _kill_process_group(proc)
    try:
        stdout, stderr = proc.communicate(timeout=10)
    except (subprocess.SubprocessError, OSError):
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                stream.close()
        stdout, stderr = "", ""
        with contextlib.suppress(subprocess.SubprocessError, OSError):
            proc.wait(timeout=10)
    return _format_shell_result(stdout, stderr, proc.returncode, timeout=timeout)


def _format_shell_result(
    stdout: str,
    stderr: str,
    returncode: int | None,
    *,
    timeout: float | None = None,
) -> str:
    """Render stdout/stderr with the exit code (and timeout, if any)."""
    if timeout is None:
        head = f"exit code: {returncode}\n"
    else:
        head = f"TIMEOUT after {timeout:g}s (process group killed)\n"
        if returncode is not None:
            head += f"exit code: {returncode}\n"
    return f"{head}STDOUT:\n{stdout}\nSTDERR:\n{stderr}"


def run_shell(command: str, *, timeout: float | None = SHELL_TIMEOUT_SECONDS) -> str:
    """Run a shell command and return its stdout and stderr.

    The command runs in its own process group (``start_new_session``),
    so on timeout the whole group is SIGKILLed and no child (e.g. a
    backgrounded ``sleep``) is left dangling. Partial output written
    before the timeout is still reported, together with a TIMEOUT
    notice and the exit code. A ``timeout`` of ``None`` or ``0``
    disables the timeout. The exit code is always included.
    """
    text = require_string(command, name="command")
    if timeout is not None and timeout <= 0:
        timeout = None
    try:
        proc = subprocess.Popen(  # noqa: S602 -- run_shell is intentionally a shell
            text,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            shell=True,
            start_new_session=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ToolError(f"Failed to execute command: {exc}") from exc
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        return _collect_timeout_result(proc, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        _kill_process_group(proc)
        raise ToolError(f"Failed to execute command: {exc}") from exc
    return _format_shell_result(stdout, stderr, proc.returncode)
