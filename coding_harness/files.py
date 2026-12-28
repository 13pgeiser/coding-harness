"""File tools: ``read_file``, ``write_file`` and ``edit_file``.

Reads preserve line endings and report 1-based line numbers; writes
are atomic (temp file in the same directory + rename, so an
interrupted write can never leave a half-written file behind).
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from .tool_args import coerce_line_number, path_from, require_string
from .tool_defs import MAX_READ_LINES, ToolError

__all__ = ["edit_file", "read_file", "write_file"]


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
    target = path_from(path, name="path")
    start = (
        1
        if start_line is None
        else coerce_line_number(
            start_line,
            name="start_line",
        )
    )
    end = None if end_line is None else coerce_line_number(end_line, name="end_line")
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
    target = path_from(path, name="path")
    text = require_string(content, name="content", allow_empty=True)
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
    target = path_from(path, name="path")
    old = require_string(old_text, name="old_text")
    new = require_string(new_text, name="new_text", allow_empty=True)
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
