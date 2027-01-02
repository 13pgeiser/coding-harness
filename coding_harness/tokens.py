"""Token counting and tool-output truncation (tiktoken ``cl100k_base``).

Counts use the real encoder when available and degrade to a
character estimate otherwise, so counting never raises on arbitrary
tool output. In the frozen executable the ``cl100k_base`` table is
bundled inside the single file and seeded into tiktoken's cache at
first use (see :func:`_seed_bundled_encoding`).
"""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import tiktoken

from .tool_defs import MAX_TOOL_TOKENS, TRUNCATION_MARKER

__all__ = [
    "count_tokens",
    "is_truncated_output",
    "truncate_tool_output",
]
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
    """Return ``True`` if ``text`` already carries a truncation notice.

    Only a notice appended by :func:`truncate_tool_output` itself
    counts: it is the final line of the text, starts with
    ``[output truncated by the harness: the original output was …``
    and names the ``(limit: … tokens)`` it cut to. A bare
    ``[output truncated`` occurring inside the *content* (e.g. a
    ``grep`` over a session log that itself recorded a truncated
    result) is data, not a truncation: treating it as one used to
    skip truncation entirely and let a 112k-token dump into the
    history uncut, past the context limit.
    """
    index = text.rfind(TRUNCATION_MARKER)
    if index == -1:
        return False
    tail = text[index:]
    return (
        "\n" not in tail
        and tail.startswith(
            f"{TRUNCATION_MARKER} by the harness: the original output was ",
        )
        and "(limit:" in tail
        and tail.rstrip().endswith("]")
    )


def truncate_tool_output(text: str, *, max_tokens: int = MAX_TOOL_TOKENS) -> str:
    """Truncate ``text`` to at most ``max_tokens`` tokens, if needed.

    Text within budget is returned unchanged. Over-budget text is cut
    on a token boundary (or, without an encoder, on a character
    boundary estimated at 4 characters per token), keeping the head of
    the output, and a notice reporting the original token count is
    appended. The notice itself is not counted against the budget.
    Text already truncated by this function is never re-truncated, so
    truncation is idempotent and never strips the notice off; a
    ``[output truncated`` inside the content is data and does not
    exempt the text.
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
        body = encoder.decode(tokens[: max(1, max_tokens)])
    return (
        f"{body}\n{TRUNCATION_MARKER} by the harness: the original output "
        f"was {total} tokens (limit: {max_tokens} tokens); the remainder "
        "was dropped so the context is not flooded. Re-run with narrower "
        "output (e.g. head, grep, or a smaller range) if you need the rest.]"
    )
