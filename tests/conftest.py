"""Shared fixtures for the test suite.

Every test runs with the current working directory changed to its
own ``tmp_path``, so tests can never read or write files relative to
the repository root (e.g. a leftover ``session.jsonl`` from a real
harness run) and stay safe to run in parallel under pytest-xdist.
Tests that need a specific directory chdir again via ``monkeypatch``;
the original directory is restored when the fixture tears down.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _isolate_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run each test in a fresh, per-test working directory."""
    monkeypatch.chdir(tmp_path)
