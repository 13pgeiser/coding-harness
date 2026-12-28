"""Tests for the package itself and its ``python -m`` entry point."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import coding_harness
import coding_harness.__main__ as package_main
from coding_harness import main as main_module


def test_version() -> None:
    assert coding_harness.__version__ == "0.1.0"
    assert coding_harness.__all__ == ["__version__"]


def test_entry_point_reexports_main() -> None:
    assert package_main.main is main_module.main


def test_root_entry_point_reexports_main() -> None:
    # The root-level ``__main__.py`` is the PyInstaller entry point; it
    # must expose the same ``main`` as the package entry point. Load it
    # by file path (importing ``__main__`` under pytest would give the
    # pytest runner instead).
    root_path = Path(__file__).resolve().parent.parent / "__main__.py"
    spec = importlib.util.spec_from_file_location(
        "coding_harness_root_main",
        root_path,
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main is main_module.main


def test_package_main_falls_back_to_absolute_import() -> None:
    # When the relative import fails (frozen executable: no parent
    # package), the absolute import still resolves ``main``. Execute
    # the module source with an empty ``__package__`` (importlib.reload
    # would restore it from the spec) so the relative import raises
    # ImportError and the fallback branch runs.
    source = Path(__file__).resolve().parent.parent / "coding_harness" / "__main__.py"
    namespace: dict[str, Any] = {
        "__package__": "",
        "__name__": "coding_harness.__main__",
        "__file__": str(source),
        "__cached__": "",
    }
    exec(compile(source.read_text(encoding="utf-8"), str(source), "exec"), namespace)  # noqa: S102
    assert namespace["main"] is main_module.main
