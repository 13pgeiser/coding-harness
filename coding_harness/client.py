"""Model resolution and usage extraction from proxy responses.

The structural protocols here tolerate SDK objects and plain dict
responses alike, since proxies vary in what ``models.list()`` returns.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Iterable

    from openai.types.chat import (
        ChatCompletionMessageParam,
        ChatCompletionToolUnionParam,
    )

__all__ = ["resolve_context_limit", "resolve_model"]


class _Completions(Protocol):
    """Structural type for ``client.chat.completions`` (SDK or test fake)."""

    def create(  # noqa: PLR0913
        self,
        *,
        model: str,
        messages: Iterable[ChatCompletionMessageParam],
        tools: Iterable[ChatCompletionToolUnionParam] | None = None,
        stream: bool = False,
        stream_options: dict[str, Any] | None = None,
        timeout: float | None = None,
        reasoning_effort: str | None = None,
    ) -> Any:  # noqa: ANN401
        """Create a chat completion (or a stream of chunks)."""
        ...


class _Chat(Protocol):
    """Structural type for ``client.chat``."""

    @property
    def completions(self) -> _Completions:
        """Return the chat completions namespace."""
        ...


class _ChatClient(Protocol):  # noqa: PYI046 -- used by agent/requests/cli, not here
    """Structural type for a client exposing ``chat.completions.create``."""

    @property
    def chat(self) -> _Chat:
        """Return the chat namespace."""
        ...


class _Models(Protocol):
    """Structural type for ``client.models``.

    The list response is intentionally untyped (``object``): the SDK
    returns a typed object, but ``resolve_model`` also tolerates plain
    dict responses from proxies.
    """

    def list(self) -> object:
        """Return the proxy's model list response (SDK object or dict)."""
        ...


class _ModelsClient(Protocol):
    """Structural type for a client exposing ``models.list``."""

    @property
    def models(self) -> _Models:
        """Return the models namespace."""
        ...


def _positive_int(value: object) -> int | None:
    """Return ``value`` if it is a positive integer, otherwise ``None``."""
    return (
        value
        if isinstance(value, int) and not isinstance(value, bool) and value > 0
        else None
    )


def _entry_value(entry: object, name: str) -> Any:  # noqa: ANN401
    """Return ``name`` from a dict or attribute-bearing model entry."""
    return entry.get(name) if isinstance(entry, dict) else getattr(entry, name, None)


def _usage_value(usage: object, name: str) -> int | None:
    """Return a token count from a usage object/dict, if it is an int."""
    value = _entry_value(usage, name)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _extract_usage(source: object) -> int | None:
    """Return the context size reported by a completion/chunk, if any.

    Prefers ``total_tokens`` and otherwise sums (or returns) the
    prompt/completion counts. Booleans and other non-integers are
    ignored, as are sources without a ``usage`` at all.
    """
    usage = (
        source.get("usage")
        if isinstance(source, dict)
        else getattr(source, "usage", None)
    )
    if usage is None:
        return None
    total = _usage_value(usage, "total_tokens")
    if total is not None:
        return total
    prompt = _usage_value(usage, "prompt_tokens")
    completion = _usage_value(usage, "completion_tokens")
    if prompt is not None and completion is not None:
        return prompt + completion
    return prompt if prompt is not None else completion


def _context_length_from_entry(entry: object) -> int | None:
    """Return the context limit advertised by one model entry, if any."""
    for field in (
        "context_length",
        "max_context_length",
        "max_model_len",
        "context_window",
        "n_ctx",
    ):
        value = _positive_int(_entry_value(entry, field))
        if value is not None:
            return value
    meta = _entry_value(entry, "meta")
    if meta is not None:
        for field in ("n_ctx", "n_ctx_train"):
            value = _positive_int(_entry_value(meta, field))
            if value is not None:
                return value
    return None


def _model_id(entry: object) -> str | None:
    """Return the id of a model entry, tolerating SDK objects and dicts."""
    if isinstance(entry, dict):
        return entry.get("id")
    return getattr(entry, "id", None)


def resolve_model(client: _ModelsClient, model: str | None = None) -> str:
    """Return ``model`` if given, otherwise the first model the proxy offers.

    Raises RuntimeError if no model was given and the proxy cannot
    provide one (request failure or empty model list).
    """
    if model:
        return model
    try:
        response = client.models.list()
    except Exception as exc:  # normalize any proxy error
        raise RuntimeError(f"Failed to list models from the proxy: {exc!s}") from exc
    data = (
        response.get("data")
        if isinstance(response, dict)
        else getattr(response, "data", None)
    )
    if not data:
        raise RuntimeError("No models available from the proxy.")
    first = _model_id(data[0])
    if not first:
        raise RuntimeError("First model returned by the proxy has no id.")
    return first


def resolve_context_limit(
    client: _ModelsClient, model: str | None = None
) -> int | None:
    """Return the context limit the proxy advertises, or ``None``.

    Prefers the entry matching ``model`` (even if it advertises no
    limit); otherwise returns the first entry that advertises one.
    Any failure to list models is non-fatal and reported as ``None``.
    """
    models = getattr(client, "models", None)
    if models is None:
        return None
    try:
        response = models.list()
    except Exception:  # noqa: BLE001 -- a missing limit must not stop the harness
        return None
    data = (
        response.get("data")
        if isinstance(response, dict)
        else getattr(response, "data", None)
    )
    if not data:
        return None
    if model:
        for entry in data:
            if _model_id(entry) == model:
                return _context_length_from_entry(entry)
    for entry in data:
        limit = _context_length_from_entry(entry)
        if limit is not None:
            return limit
    return None
