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
#
# ARGS is expanded unquoted, so the shell splits it into separate
# arguments; quote the value on the make command line (double quotes).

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
RUFF := $(VENV)/bin/ruff
TY := $(VENV)/bin/ty

ARGS ?=

.DEFAULT_GOAL := run

.PHONY: run setup check dev-setup mrproper help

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

mrproper:
	rm -rf $(VENV)

help:
	@echo "Usage: make [run|setup|check|mrproper]"
	@echo "  make run [ARGS=\"--base-url URL --model MODEL\"]"
	@echo "  make setup     create venv/ if it does not exist"
	@echo "  make check     lint, type-check, and test (100% coverage)"
	@echo "  make mrproper  remove venv/"
