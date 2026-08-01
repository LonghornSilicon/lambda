// regadd.f — ordered DESIGN filelist for the `regadd` top.
//
// Convention demo (docs/rtl_conventions.md §3): ONE ordered `.f` per top,
// consumed by BOTH the simulator and the hardening flow so they can never
// disagree on compile order. Order is: include dirs -> packages -> interfaces
// -> leaf modules -> top. `regadd` is itself a leaf, so it is last here.
//
// Same CONTENT, two invocations:
//   iverilog -g2012 -c filelists/regadd.f ...      (sim / Icarus command file)
//   verilator --lint-only -f filelists/regadd.f    (lint / hardening front-end)
// Both tools also accept `+incdir+` and `//` comments in a command file.
//
// This is the DESIGN list (synthesizable RTL only). The sim harness
// tb/regadd/regadd_tb_top.sv is added by the Makefile for `make test`; it is
// deliberately NOT here so hardening never sees testbench code.

// --- include search paths (so `include finds the *_params.svh headers) ---
+incdir+include
+incdir+include/regadd

// --- packages first (compiled once, imported everywhere) ---
include/tmpl_pkg.svh

// --- interfaces (depend on packages) ---
include/regadd/regadd_if.sv

// --- leaf / top module (depends on package + interface + params header) ---
rtl/regadd/regadd.sv
