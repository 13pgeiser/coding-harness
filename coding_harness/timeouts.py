"""Step timeouts: run a step on a daemon thread with a deadline."""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

__all__ = ["StepTimeoutError", "run_with_timeout"]


class StepTimeoutError(TimeoutError):
    """A step exceeded the step timeout and was cancelled."""


def run_with_timeout(
    func: Callable[..., Any],
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
    *,
    timeout: float | None,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:  # noqa: ANN401
    """Run ``func`` on a daemon thread, raising :class:`StepTimeoutError`.

    The call is abandoned if it does not finish within ``timeout``
    seconds.

    A Python thread cannot be killed, so on timeout the caller stops
    waiting and the abandoned thread runs to completion in the
    background (it is a daemon, so it never blocks exit). This bounds
    the *wait* for a step; it does not interrupt the underlying work —
    for ``run_shell`` the process-group SIGKILL does that instead.
    A ``timeout`` of ``None`` or ``0`` disables the deadline.
    ``sleep`` is injectable for tests. Results and exceptions are
    propagated unchanged.
    """
    if not timeout or timeout <= 0:
        return func(*args, **(kwargs or {}))
    outcome: dict[str, Any] = {}
    errors: list[BaseException] = []

    def _target() -> None:
        try:
            outcome["result"] = func(*args, **(kwargs or {}))
        except BaseException as exc:  # noqa: BLE001 -- re-raised by the caller
            errors.append(exc)

    worker = threading.Thread(target=_target, daemon=True)
    worker.start()
    deadline = time.monotonic() + timeout
    while worker.is_alive():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        sleep(min(0.05, remaining))
    if worker.is_alive():
        raise StepTimeoutError(
            f"step exceeded the {timeout:g}s step timeout and was cancelled",
        )
    if errors:
        raise errors[0]
    return outcome.get("result")
