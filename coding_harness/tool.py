"""Tools the agent can use: shell execution and file access.

The public entry point for the agent loop is :func:`execute_tool`, which
dispatches by name and reports every failure as a string (never by
raising), so the model can read the error and retry.  The individual
``read_file`` / ``write_file`` / ``edit_file`` / ``run_shell``
functions raise :class:`ToolError` with a clear message on invalid
input or impossible operations instead of failing silently.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import tiktoken

if TYPE_CHECKING:
    from collections.abc import Callable

    from openai.types.chat import ChatCompletionToolUnionParam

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
_ENCODER_UNSET = object()
_ENCODER_CACHE: Any = _ENCODER_UNSET
#: The tiktoken encoding used for token counting, and the upstream
#: ``.tiktoken`` file it is loaded from. The file's SHA-1 of its URL is
#: the cache key tiktoken uses (see :func:`_seed_bundled_encoding`).
_ENCODING_NAME = "cl100k_base"
_ENCODING_URL = (
    "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
)
#: SHA-256 of the upstream ``cl100k_base.tiktoken`` file, as declared by
#: ``tiktoken_ext.openai_public``: a bundled copy that does not match is
#: ignored rather than trusted.
_ENCODING_SHA256 = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"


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


# 2. Helpers -----------------------------------------------------------------


def _require_string(value: Any, *, name: str, allow_empty: bool = False) -> str:  # noqa: ANN401
    """Return ``value`` as a string, or raise ToolError explaining why not."""
    if not isinstance(value, str):
        raise ToolError(
            f"Argument '{name}' must be a string, got {type(value).__name__}.",
        )
    if not allow_empty and not value.strip():
        raise ToolError(f"Argument '{name}' must not be empty.")
    return value


def _path_from(value: Any, *, name: str) -> Path:  # noqa: ANN401
    """Build a Path from an argument, rejecting non-strings and NUL bytes."""
    text = _require_string(value, name=name)
    if "\x00" in text:
        raise ToolError(f"Invalid path for '{name}': {text!r} contains a NUL byte.")
    return Path(text)


def _coerce_line_number(value: Any, *, name: str) -> int:  # noqa: ANN401
    """Coerce an int or integer string to a 1-based line number."""
    if isinstance(value, bool):
        raise ToolError(f"Argument '{name}' must be an integer, got {value!r}.")
    if isinstance(value, int):
        number = value
    elif isinstance(value, str):
        try:
            number = int(value.strip(), 10)
        except ValueError as exc:
            raise ToolError(
                f"Argument '{name}' must be an integer, got {value!r}.",
            ) from exc
    else:
        raise ToolError(
            f"Argument '{name}' must be an integer, got {value!r} "
            f"({type(value).__name__}).",
        )
    if number < 1:
        raise ToolError(f"Argument '{name}' must be at least 1, got {number}.")
    return number


def _read_text_file(path: Path) -> str:
    """Read a regular UTF-8 text file, preserving line endings."""
    if not path.exists():
        raise ToolError(f"File not found: {path}")
    if path.is_dir():
        raise ToolError(f"Path is a directory, not a file: {path}")
    if not path.is_file():
        raise ToolError(f"Path is not a regular file: {path}")
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return handle.read()
    except UnicodeDecodeError as exc:
        raise ToolError(
            f"File is not valid UTF-8 text: {path} ({exc})",
        ) from exc
    except OSError as exc:
        raise ToolError(f"Cannot read file {path}: {exc}") from exc


def _atomic_write_text(path: Path, content: str) -> None:
    """Write ``content`` to ``path`` atomically, creating parent directories.

    The content is written to a temporary file in the same directory
    and renamed over ``path`` only once complete, so a failed write
    never leaves a truncated file behind. An existing file's
    permission bits are preserved.
    """
    if path.is_dir():
        raise ToolError(f"Path is a directory, not a file: {path}")
    parent = path.parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ToolError(
            f"Cannot create parent directory {parent} for {path}: {exc}",
        ) from exc
    try:
        mode = path.stat().st_mode
    except OSError:
        mode = None
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=str(parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            tmp_path.chmod(mode)
        tmp_path.replace(path)
    except (OSError, UnicodeEncodeError, ValueError) as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise ToolError(f"Cannot write file {path}: {exc}") from exc


# 3. Tool implementations ----------------------------------------------------


def _bundled_encoding_path() -> Path | None:
    """Return the bundled ``cl100k_base.tiktoken`` path, if one exists.

    In a PyInstaller bundle the encoding data is unpacked under
    ``sys._MEIPASS`` (``coding_harness.spec`` adds it with
    ``--add-data``); in a plain checkout it sits next to this module.
    Returns ``None`` when neither location has a copy.
    """
    base = getattr(sys, "_MEIPASS", None)
    if base:
        candidate = Path(base) / "coding_harness" / "cl100k_base.tiktoken"
        if candidate.is_file():
            return candidate
        # Fall through: a plain run with a stale ``_MEIPASS`` set by a
        # parent process should still find the module-local copy.
    candidate = Path(__file__).resolve().parent / "cl100k_base.tiktoken"
    return candidate if candidate.is_file() else None


def _seed_bundled_encoding() -> None:
    """Seed tiktoken's cache from a bundled ``cl100k_base`` copy.

    tiktoken downloads the encoding file on first use and caches it
    under the SHA-1 of its URL (``TIKTOKEN_CACHE_DIR`` /
    ``DATA_GYM_CACHE_DIR`` / ``$TMPDIR/data-gym-cache``). The frozen
    executable may run offline, so the build ships the file inside the
    bundle; copying it into the cache dir (atomically, and only if its
    SHA-256 matches the upstream hash) makes the first
    ``tiktoken.get_encoding`` work without a download. A missing,
    mismatched, or unwritable bundle is ignored — the normal download
    path (and, failing that, the character estimate) still applies.
    """
    bundled = _bundled_encoding_path()
    if bundled is None:
        return
    # The fallback is always non-empty, so ``cache_dir`` is never "".
    cache_dir = (
        os.environ.get("TIKTOKEN_CACHE_DIR")
        or os.environ.get("DATA_GYM_CACHE_DIR")
        or str(Path(tempfile.gettempdir()) / "data-gym-cache")
    )
    try:
        data = bundled.read_bytes()
    except OSError:
        return
    if hashlib.sha256(data).hexdigest() != _ENCODING_SHA256:
        return
    # SHA-1 here is only tiktoken's cache-key derivation, not a security
    # check (integrity is the SHA-256 comparison above).
    cache_path = Path(cache_dir) / hashlib.sha1(_ENCODING_URL.encode()).hexdigest()  # noqa: S324
    try:
        if cache_path.is_file() and cache_path.read_bytes() == data:
            return
    except OSError:
        return
    tmp_path: Path | None = None
    try:
        cache_dir_path = Path(cache_dir)
        cache_dir_path.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=cache_dir_path,
            prefix=cache_path.name + ".",
            suffix=".tmp",
            delete=False,
        ) as handle:
            handle.write(data)
            tmp_path = Path(handle.name)
        tmp_path.replace(cache_path)
    except OSError:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _get_encoder() -> Any:  # noqa: ANN401
    """Return a cached tiktoken encoder, or ``None`` if unavailable.

    ``cl100k_base`` is used because the proxy serves arbitrary models
    (not necessarily OpenAI ones) and it is the most widely supported
    encoding; token counts are a budget heuristic, not an exact
    per-model accounting. The encoder is loaded lazily and cached: a
    failure (e.g. no network to fetch the encoding data) degrades to
    ``None``, in which case token counting and truncation fall back to
    an approximate character-based estimate instead of failing the
    tool call. A bundled encoding copy (PyInstaller bundle, see
    :func:`_seed_bundled_encoding`) is seeded into tiktoken's cache
    first, so the frozen executable works offline.
    """
    global _ENCODER_CACHE  # noqa: PLW0603 -- process-wide cache, by design
    if _ENCODER_CACHE is not _ENCODER_UNSET:
        return _ENCODER_CACHE
    _seed_bundled_encoding()
    try:
        _ENCODER_CACHE = tiktoken.get_encoding(_ENCODING_NAME)
    except Exception:  # noqa: BLE001 -- degrade to a fallback estimate
        _ENCODER_CACHE = None
    return _ENCODER_CACHE


def _estimate_tokens(text: str) -> int:
    """Estimate tokens without an encoder: ~4 characters per token."""
    return max(1, len(text) // 4) if text else 0


def _encode_ordinary(encoder: Any, text: str) -> list[int] | None:  # noqa: ANN401
    """Encode ``text`` as ordinary BPE tokens, or ``None`` on failure.

    ``disallowed_special=()`` encodes special-token literals such as
    ``<|endoftext|>`` as ordinary text instead of raising ``ValueError``
    (the default) or collapsing them to a single special token
    (``allowed_special="all"``): tool output is data the model reads,
    so its cost must be measured as written. A failing encoder
    degrades to ``None`` so callers fall back to the character
    estimate instead of failing the tool call.
    """
    try:
        return encoder.encode(text, disallowed_special=())
    except Exception:  # noqa: BLE001 -- degrade to the char estimate
        return None


def count_tokens(text: str) -> int:
    """Count tokens in ``text`` with tiktoken (fallback: char estimate).

    Special-token literals in the text (e.g. ``<|endoftext|>``) are
    ordinary data, not control tokens, so they are encoded as normal
    BPE tokens and never raise. If the encoder is unavailable or
    fails, the character estimate is used instead of failing the
    caller.
    """
    if not text:
        return 0
    encoder = _get_encoder()
    if encoder is None:
        return _estimate_tokens(text)
    tokens = _encode_ordinary(encoder, text)
    if tokens is None:
        return _estimate_tokens(text)
    return len(tokens)


def is_truncated_output(text: str) -> bool:
    """Return ``True`` if ``text`` already carries a truncation marker."""
    return TRUNCATION_MARKER in text


def truncate_tool_output(text: str, *, max_tokens: int = MAX_TOOL_TOKENS) -> str:
    """Truncate ``text`` to at most ``max_tokens`` tokens, if needed.

    Text within budget is returned unchanged. Over-budget text is cut
    on a token boundary (or, without an encoder, on a character
    boundary estimated at 4 characters per token), keeping the head of
    the output, and a notice reporting the original token count is
    appended. The notice itself is not counted against the budget.
    Truncated text is never re-truncated, so truncation is idempotent
    and never strips the notice off.
    """
    if max_tokens <= 0 or not text or is_truncated_output(text):
        return text
    total = count_tokens(text)
    if total <= max_tokens:
        return text
    encoder = _get_encoder()
    tokens = None if encoder is None else _encode_ordinary(encoder, text)
    if tokens is None:
        keep = max(0, (max_tokens - 1) * 4)
        body = text[:keep]
    else:
        body = encoder.decode(tokens[:max_tokens])
    return (
        f"{body}\n{TRUNCATION_MARKER} by the harness: the original output "
        f"was {total} tokens (limit: {max_tokens} tokens); the remainder "
        "was dropped so the context is not flooded. Re-run with narrower "
        "output (e.g. head, grep, or a smaller range) if you need the rest.]"
    )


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
    text = _require_string(command, name="command")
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


def read_file(
    path: str,
    start_line: int | str | None = None,
    end_line: int | str | None = None,
) -> str:
    """Read lines ``start_line``..``end_line`` (1-based, inclusive) of a file.

    Both bounds default to the whole file; ``end_line`` beyond the
    last line is clamped. The returned lines are prefixed with their
    1-based line numbers. Raises ToolError for a missing/non-text
    file, an invalid or out-of-range range, or a range longer than
    ``MAX_READ_LINES``.
    """
    target = _path_from(path, name="path")
    start = (
        1
        if start_line is None
        else _coerce_line_number(
            start_line,
            name="start_line",
        )
    )
    end = None if end_line is None else _coerce_line_number(end_line, name="end_line")
    if end is not None and end < start:
        raise ToolError(
            f"end_line ({end}) must not be before start_line ({start}).",
        )
    text = _read_text_file(target)
    lines = text.splitlines()
    total = len(lines)
    if total == 0:
        if start > 1:
            raise ToolError(
                f"start_line {start} is beyond end of file: {target} "
                "is empty (0 lines).",
            )
        return "File is empty (0 lines)."
    if start > total:
        raise ToolError(
            f"start_line {start} is beyond end of file: {target} has {total} "
            f"line(s); use start_line between 1 and {total}.",
        )
    last = total if end is None else min(end, total)
    if last - start + 1 > MAX_READ_LINES:
        raise ToolError(
            f"Requested range {start}-{last} ({last - start + 1} lines) "
            f"exceeds the maximum of {MAX_READ_LINES} lines per read_file "
            f"call; narrow the range (for example start_line={start}, "
            f"end_line={start + MAX_READ_LINES - 1}).",
        )
    return "\n".join(f"{n}: {lines[n - 1]}" for n in range(start, last + 1))


def write_file(path: str, content: str) -> str:
    """Create or overwrite ``path`` with ``content`` (atomically)."""
    target = _path_from(path, name="path")
    text = _require_string(content, name="content", allow_empty=True)
    existed = target.is_file()
    _atomic_write_text(target, text)
    verb = "Overwrote" if existed else "Created"
    return f"{verb} {target} ({len(text)} characters)."


def edit_file(
    path: str,
    old_text: str,
    new_text: str,
    *,
    replace_all: bool = False,
) -> str:
    """Replace ``old_text`` with ``new_text`` in ``path`` (atomically).

    By default ``old_text`` must occur exactly once; pass
    ``replace_all=True`` to replace every occurrence. Raises
    ToolError if the file is missing/non-text, ``old_text`` is empty
    or not found, occurs more than once without ``replace_all``, or
    equals ``new_text``.
    """
    target = _path_from(path, name="path")
    old = _require_string(old_text, name="old_text")
    new = _require_string(new_text, name="new_text", allow_empty=True)
    if not isinstance(replace_all, bool):
        raise ToolError(
            f"Argument 'replace_all' must be a boolean, "
            f"got {type(replace_all).__name__}.",
        )
    if old == new:
        raise ToolError("old_text and new_text are identical; nothing to change.")
    text = _read_text_file(target)
    count = text.count(old)
    if count == 0:
        raise ToolError(
            f"old_text not found in {target}; edit_file requires the exact "
            "text to replace. Re-read the file with read_file and copy "
            "old_text exactly, including whitespace and indentation.",
        )
    if count > 1 and not replace_all:
        raise ToolError(
            f"old_text occurs {count} times in {target}; include more "
            "surrounding context to make it unique, or pass "
            "replace_all=true to replace every occurrence.",
        )
    updated = text.replace(old, new) if replace_all else text.replace(old, new, 1)
    _atomic_write_text(target, updated)
    noun = "occurrences" if count > 1 else "occurrence"
    return f"Edited {target}: replaced {count} {noun}."


# 4. Dispatch from the agent loop ---------------------------------------------


def _get_alias(args: dict[str, Any], *names: str) -> tuple[str | None, Any]:
    """Return ``(name, value)`` for the first alias present in ``args``."""
    for name in names:
        if name in args:
            return name, args[name]
    return None, None


def _required_alias(args: dict[str, Any], *names: str, tool: str) -> Any:  # noqa: ANN401
    """Return the value of a required argument, or raise ToolError."""
    name, value = _get_alias(args, *names)
    if name is None:
        accepted = " or ".join(f"'{alias}'" for alias in names)
        raise ToolError(f"Missing required argument {accepted} for {tool}.")
    return value


def _run_shell_tool(args: dict[str, Any]) -> str:
    """Dispatch ``run_shell`` from a model-supplied argument dict."""
    timeout = _tool_timeout_seconds(args)
    if timeout is None:
        return run_shell(_required_alias(args, "command", tool="run_shell"))
    return run_shell(
        _required_alias(args, "command", tool="run_shell"),
        timeout=timeout,
    )


def _tool_timeout_seconds(args: dict[str, Any]) -> float | None:
    """Return the optional per-call ``timeout`` override, or ``None``.

    Accepts positive ints/floats (and numeric strings) of seconds;
    anything else is ignored, leaving the default timeout in place.
    """
    value = args.get("timeout")
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if value > 0 else None
    if isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None
        return number if number > 0 else None
    return None


def _read_file_tool(args: dict[str, Any]) -> str:
    """Dispatch ``read_file`` from a model-supplied argument dict.

    Besides the advertised ``path``/``start_line``/``end_line``,
    common aliases (``file_path``, ``start``, ``offset``, ``end``,
    ``stop_line``) and ``limit`` (number of lines from the start) are
    accepted; passing both ``end_line`` and ``limit`` is an error.
    """
    path = _required_alias(
        args,
        "path",
        "file_path",
        "filepath",
        "filename",
        tool="read_file",
    )
    start_name, start_value = _get_alias(args, "start_line", "start", "offset")
    end_name, end_value = _get_alias(args, "end_line", "end", "stop_line")
    limit_name, limit_value = _get_alias(args, "limit")
    if limit_name is not None:
        if end_name is not None:
            raise ToolError(
                "Pass either 'end_line' or 'limit' for read_file, not both.",
            )
        limit = _coerce_line_number(limit_value, name="limit")
        start = (
            1
            if start_name is None
            else _coerce_line_number(
                start_value,
                name="start_line",
            )
        )
        return read_file(path, start, start + limit - 1)
    return read_file(path, start_value, end_value)


def _write_file_tool(args: dict[str, Any]) -> str:
    """Dispatch ``write_file`` from a model-supplied argument dict."""
    path = _required_alias(
        args,
        "path",
        "file_path",
        "filepath",
        "filename",
        tool="write_file",
    )
    content = _required_alias(
        args,
        "content",
        "contents",
        "text",
        "data",
        tool="write_file",
    )
    return write_file(path, content)


def _edit_file_tool(args: dict[str, Any]) -> str:
    """Dispatch ``edit_file`` from a model-supplied argument dict."""
    path = _required_alias(
        args,
        "path",
        "file_path",
        "filepath",
        "filename",
        tool="edit_file",
    )
    old = _required_alias(
        args,
        "old_text",
        "old_str",
        "search",
        "find",
        tool="edit_file",
    )
    new = _required_alias(
        args,
        "new_text",
        "new_str",
        "replacement",
        "replace",
        tool="edit_file",
    )
    name, value = _get_alias(args, "replace_all", "all", "replace_everywhere")
    return edit_file(path, old, new, replace_all=False if name is None else value)


_HANDLERS: dict[str, Callable[[dict[str, Any]], str]] = {
    "run_shell": _run_shell_tool,
    "read_file": _read_file_tool,
    "write_file": _write_file_tool,
    "edit_file": _edit_file_tool,
}


def execute_tool(name: str, args: dict[str, Any]) -> str:
    """Execute a tool by name and return its output as a string.

    Unknown tools and execution failures (missing/invalid arguments,
    I/O errors, timeouts, unexpected errors) are reported as strings
    instead of raising, so the agent loop can feed them back to the
    model. A result over :data:`MAX_TOOL_TOKENS` tokens is truncated
    (with a notice) before it is returned, so one tool call cannot
    flood the context.
    """
    handler = _HANDLERS.get(name)
    if handler is None:
        return f"Unknown tool: {name}"
    if not isinstance(args, dict):
        return (
            f"Error executing {name}: arguments must be an object (dict), "
            f"got {type(args).__name__}."
        )
    try:
        result = handler(args)
    except ToolError as exc:
        result = f"Error executing {name}: {exc}"
    except Exception as exc:  # noqa: BLE001 -- failures must reach the model
        result = f"Error executing {name}: {exc}"
    return truncate_tool_output(result)
