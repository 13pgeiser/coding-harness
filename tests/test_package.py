"""Tests for the package itself and its ``python -m`` entry point."""

from __future__ import annotations

import coding_harness
import coding_harness.__main__ as package_main
from coding_harness import main as main_module


def test_version() -> None:
    assert coding_harness.__version__ == "0.1.0"
    assert coding_harness.__all__ == ["__version__"]


def test_entry_point_reexports_main() -> None:
    assert package_main.main is main_module.main
