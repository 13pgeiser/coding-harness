"""Frozen-executable entry point for PyInstaller.

PyInstaller freezes a *script* as the top-level ``__main__`` module, so
``coding_harness/__main__.py`` cannot use a relative import there (and
freezing that file directly breaks for the same reason). This thin
root-level script imports the absolute package entry point instead, and
PyInstaller bundles the ``coding_harness`` package alongside it.
``python -m coding_harness`` does not use this file.
"""

import sys

from coding_harness.main import main

if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
