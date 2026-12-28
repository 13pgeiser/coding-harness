"""Entry point for ``python -m coding_harness`` and the frozen executable.

PyInstaller runs the frozen script as a top-level ``__main__`` module
with no parent package, so the relative import below fails there.
Fall back to the absolute import: ``coding_harness.main`` is a real
package module in both layouts (``python -m coding_harness`` runs this
file as ``coding_harness.__main__``).
"""

import sys

try:
    from .main import main
except ImportError:  # frozen executable: no parent package
    from coding_harness.main import main

if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
