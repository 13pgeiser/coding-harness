# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the single-file ``coding-harness`` executable.

Build with ``make release`` (which installs PyInstaller into ``venv/``
first) or directly with ``venv/bin/pyinstaller --noconfirm
coding_harness.spec``. The result is ``dist/coding-harness``; ``make
install`` copies it to ``~/bin/coding-harness``.

The entry point is the root-level ``__main__.py`` script, not
``coding_harness/__main__.py``: PyInstaller freezes a script as the
top-level ``__main__`` module with no parent package, so the package
entry point's relative import fails there. The script imports
``coding_harness.main`` absolutely instead.

``tiktoken`` normally downloads the ``cl100k_base`` BPE table on first
use and caches it under the SHA-1 of its URL. The frozen executable may
run offline, so the table is fetched once at build time, verified
against the upstream SHA-256, and shipped inside the bundle
(``--add-data``); ``coding_harness.tokens._seed_bundled_encoding`` seeds
it into tiktoken's cache at runtime. The fetched copy is cached in
``build/tiktoken/`` (git-ignored) so rebuilds do not re-download it.
"""

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(SPEC).resolve().parent  # noqa: F821 -- SPEC is injected by PyInstaller
ENCODING_URL = (
    "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
)
ENCODING_SHA256 = (
    "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
)
CACHE_DIR = ROOT / "build" / "tiktoken"
CACHE_FILE = CACHE_DIR / "cl100k_base.tiktoken"


def fetch_encoding() -> Path:
    """Return the verified ``cl100k_base.tiktoken`` file, fetching if needed."""
    if CACHE_FILE.is_file() and (
        hashlib.sha256(CACHE_FILE.read_bytes()).hexdigest() == ENCODING_SHA256
    ):
        return CACHE_FILE
    try:
        with urllib.request.urlopen(ENCODING_URL, timeout=60) as response:  # noqa: S310
            data = response.read()
    except Exception as exc:  # noqa: BLE001 -- re-raised as a build error
        raise RuntimeError(
            f"cannot fetch {ENCODING_URL} for the frozen build: {exc}"
        ) from exc
    if hashlib.sha256(data).hexdigest() != ENCODING_SHA256:
        raise RuntimeError(f"SHA-256 mismatch for {ENCODING_URL}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=CACHE_DIR, prefix=".cl100k_base", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        Path(tmp_name).replace(CACHE_FILE)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    return CACHE_FILE


ENCODING_FILE = fetch_encoding()

block_cipher = None  # noqa: F841 -- kept for PyInstaller spec compatibility

a = Analysis(
    [str(ROOT / "__main__.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[(str(ENCODING_FILE), "coding_harness")],
    hiddenimports=[
        # tiktoken discovers its encodings via pkgutil over the
        # tiktoken_ext namespace package; the dynamic import is not
        # visible to static analysis, so force it in.
        "tiktoken_ext.openai_public",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)  # noqa: F821

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="coding-harness",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)