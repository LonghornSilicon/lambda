# Makefile — generic, module-keyed build/lint/sim for the mirrored-tree layout.
# author: themoddedcube <themoddedcube@gmail.com>
#
# The whole point of the mirrored `include/ <-> rtl/ <-> tb/` tree (all sharing
# the same `<mod>/` subpath) is that ONE generic target builds ANY module by
# NAME — no per-module Makefile edits. Everything keys on MOD:
#
#   make lint MOD=regadd     # verilator --lint-only on the module's design .f
#   make test MOD=regadd     # cocotb sim (Icarus) of tb/regadd/test_regadd.py
#   make help                # list modules discovered from filelists/
#
# A module is "known" iff filelists/<mod>.f exists. Adding a module = drop its
# files into include/<mod>/, rtl/<mod>/, tb/<mod>/ and add filelists/<mod>.f.

MOD       ?=
VERILATOR ?= verilator

FLIST = filelists/$(MOD).f

# Every module that has an ordered filelist.
MODULES := $(patsubst filelists/%.f,%,$(wildcard filelists/*.f))

.PHONY: all help lint test clean _require_mod

all: help

help:
	@echo "Mirrored-tree generic Makefile (key on MOD=<module>)"
	@echo "  make lint MOD=<mod>   verilator --lint-only on filelists/<mod>.f"
	@echo "  make test MOD=<mod>   cocotb (Icarus) sim of tb/<mod>/test_<mod>.py"
	@echo ""
	@echo "known modules: $(MODULES)"

_require_mod:
	@test -n "$(MOD)" || { echo "error: set MOD=<module>, e.g. make test MOD=regadd"; exit 2; }
	@test -f "$(FLIST)" || { echo "error: no filelist $(FLIST) (known: $(MODULES))"; exit 2; }

# --- lint: SHALL be clean (docs/rtl_conventions.md §4). Same .f as hardening. ---
lint: _require_mod
	@if command -v $(VERILATOR) >/dev/null 2>&1; then \
	  echo "$(VERILATOR) --lint-only -Wall --top-module $(MOD) -f $(FLIST)"; \
	  $(VERILATOR) --lint-only -Wall --top-module $(MOD) -f $(FLIST); \
	else \
	  echo "[lint] verilator not found — skipping locally; the rtl-lint CI gate runs it. MOD=$(MOD)"; \
	fi

# --- test: self-checking, multi-seed cocotb sim over the same ordered .f. ---
test: _require_mod
	$(MAKE) -f sim.mk sim MOD=$(MOD)

clean:
	rm -rf sim_build results.xml
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
