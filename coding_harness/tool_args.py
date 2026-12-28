"""Argument validation shared by the file and shell tools."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .tool_defs import ToolError

__all__ = ["coerce_line_number", "path_from", "require_string"]


def require_string(value: Any, *, name: str, allow_empty: bool = False) -> str:  # noqa: ANN401
    """Return ``value`` as a string, or raise ToolError explaining why not."""
    if not isinstance(value, str):
        raise ToolError(
            f"Argument '{name}' must be a string, got {type(value).__name__}.",
        )
    if not allow_empty and not value.strip():
        raise ToolError(f"Argument '{name}' must not be empty.")
    return value


def path_from(value: Any, *, name: str) -> Path:  # noqa: ANN401
    """Build a Path from an argument, rejecting non-strings and NUL bytes."""
    text = require_string(value, name=name)
    if "\x00" in text:
        raise ToolError(f"Invalid path for '{name}': {text!r} contains a NUL byte.")
    return Path(text)


def coerce_line_number(value: Any, *, name: str) -> int:  # noqa: ANN401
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
