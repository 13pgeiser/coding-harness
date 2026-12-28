# Minimal coding harness.
#
#   make setup               create venv/ (and install requirements.txt) if needed
#   make run                 ensure setup, then run the application
#   make run ARGS="--model foo --base-url http://localhost:9931/v1"
#                            pass arguments to the application
#   make mrproper            remove venv/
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

ARGS ?=

.DEFAULT_GOAL := run

.PHONY: run setup mrproper help

run: setup
	$(PYTHON) -m coding_harness $(ARGS)

setup: $(SETUP_STAMP)

$(SETUP_STAMP): requirements.txt
	rm -rf $(VENV)
	$(PYTHON3) -m venv $(VENV)
	$(PIP) install -r requirements.txt
	touch $@

mrproper:
	rm -rf $(VENV)

help:
	@echo "Usage: make [run|setup|mrproper]"
	@echo "  make run [ARGS=\"--base-url URL --model MODEL\"]"
	@echo "  make setup     create venv/ if it does not exist"
	@echo "  make mrproper  remove venv/"
