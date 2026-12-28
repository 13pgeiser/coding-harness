# Minimal coding harness.
#
#   make setup               create venv/ (and install requirements.txt) if needed
#   make run                 ensure setup, then run the application
#   make run ARGS="--model foo --base-url http://localhost:9931/v1"
#                            pass arguments to the application
#   make mrproper            remove venv/
#   make check               lint (ruff), type-check (ty), and test with
#                            100% coverage; installs requirements-dev.txt
#                            into venv/ if needed
#   make release             build the single-file executable dist/coding-harness
#                            (PyInstaller, --onefile); installs
#                            requirements-release.txt into venv/ if needed
#   make install             build the executable (make release) and copy
#                            it to ~/bin/coding-harness
#   make clean               remove build artifacts (build/, dist/)
#
# ARGS is expanded unquoted, so the shell splits it into separate
# arguments; quote the value on the make command line (double quotes).
#
# The release/install targets are host-specific: the executable is
# built for the platform and Python of venv/ and runs only there.
# `make release` downloads the tiktoken cl100k_base table once (cached
# in build/tiktoken/, git-ignored) and verifies its SHA-256; the table
# is bundled so the executable counts tokens offline.

PYTHON3 ?= python3
VENV ?= venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
# Stamp file (a regular file, unlike the venv/bin/python symlink) marking
# a completed setup; recreated only when missing or requirements.txt changes.
SETUP_STAMP := $(VENV)/.setup-complete
# Same idea for the development dependencies (requirements-dev.txt),
# layered on top of the runtime setup above.
DEV_SETUP_STAMP := $(VENV)/.setup-dev-complete
# Same idea for the release dependencies (requirements-release.txt),
# layered on top of the runtime setup above.
RELEASE_SETUP_STAMP := $(VENV)/.setup-release-complete
RUFF := $(VENV)/bin/ruff
TY := $(VENV)/bin/ty
PYINSTALLER := $(VENV)/bin/pyinstaller

ARGS ?=
# Where `make install` puts the executable (override with INSTALL_DIR=...).
INSTALL_DIR ?= $(HOME)/bin
EXE := dist/coding-harness

.DEFAULT_GOAL := run

.PHONY: run setup check dev-setup release release-setup install clean mrproper help

run: setup
	$(PYTHON) -m coding_harness $(ARGS)

setup: $(SETUP_STAMP)

$(SETUP_STAMP): requirements.txt
	rm -rf $(VENV)
	$(PYTHON3) -m venv $(VENV)
	$(PIP) install -r requirements.txt
	touch $@

check: dev-setup
	$(RUFF) check .
	$(RUFF) format --check .
	$(TY) check --python $(PYTHON) .
	$(PYTHON) -m pytest

dev-setup: $(DEV_SETUP_STAMP)

$(DEV_SETUP_STAMP): $(SETUP_STAMP) requirements-dev.txt
	$(PIP) install -r requirements-dev.txt
	touch $@

release: release-setup
	$(PYINSTALLER) --noconfirm --clean coding_harness.spec
	@test -x $(EXE)

release-setup: $(RELEASE_SETUP_STAMP)

$(RELEASE_SETUP_STAMP): $(SETUP_STAMP) requirements-release.txt
	$(PIP) install -r requirements-release.txt
	touch $@

install: release
	mkdir -p $(INSTALL_DIR)
	cp $(EXE) $(INSTALL_DIR)/coding-harness
	chmod +x $(INSTALL_DIR)/coding-harness

clean:
	rm -rf build dist

mrproper: clean
	rm -rf $(VENV)

help:
	@echo "Usage: make [run|setup|check|release|install|clean|mrproper]"
	@echo "  make run [ARGS=\"--base-url URL --model MODEL\"]"
	@echo "  make setup     create venv/ if it does not exist"
	@echo "  make check     lint, type-check, and test (100% coverage)"
	@echo "  make release   build the single-file executable dist/coding-harness"
	@echo "  make install   build the executable and copy it to ~/bin/coding-harness"
	@echo "  make clean     remove build/ and dist/"
	@echo "  make mrproper  remove venv/ (and build artifacts)"
