# sim.mk — cocotb wiring for the generic `make test MOD=<mod>` target.
# author: themoddedcube <themoddedcube@gmail.com>
#
# Invoked as `$(MAKE) -f sim.mk sim MOD=<mod>` by the top Makefile. It parses the
# module's ordered design filelist (filelists/<mod>.f), adds the sim-only harness
# tb/<mod>/<mod>_tb_top.sv, and hands the result to cocotb's stock Makefile.sim.
# Keeping this in its own file means the top Makefile's `lint` target does not
# drag in cocotb's include.

ifndef MOD
$(error set MOD=<module>, e.g. make test MOD=regadd)
endif

FLIST := filelists/$(MOD).f

# Parse the .f: drop `//` comment lines and blank lines, then split include dirs
# from source files. `filter`/`filter-out` preserve the ordered-compile order.
FLIST_CLEAN := $(shell grep -v '^//' $(FLIST) 2>/dev/null | grep -v '^[[:space:]]*$$')
FL_INC      := $(filter +incdir+%,$(FLIST_CLEAN))
FL_SRCS     := $(filter-out +incdir+%,$(FLIST_CLEAN))
# Icarus on this box wants attached -Idir on the command line (bare +incdir+ is
# only honoured inside a -c command file), so translate +incdir+X -> -IX.
FL_INCDIRS  := $(patsubst +incdir+%,-I%,$(FL_INC))

SIM           ?= icarus
TOPLEVEL_LANG ?= verilog

# Design sources (ordered) + the sim-only flat-port harness.
VERILOG_SOURCES := $(abspath $(FL_SRCS)) $(abspath tb/$(MOD)/$(MOD)_tb_top.sv)
TOPLEVEL        := $(MOD)_tb_top
MODULE          := test_$(MOD)

# Include dirs -> Icarus.
COMPILE_ARGS += -g2012 $(FL_INCDIRS)

# cocotb finds test_<mod>.py on PYTHONPATH.
export PYTHONPATH := $(CURDIR)/tb/$(MOD):$(PYTHONPATH)

include $(shell cocotb-config --makefiles)/Makefile.sim
