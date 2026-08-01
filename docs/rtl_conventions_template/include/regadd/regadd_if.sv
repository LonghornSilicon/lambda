// regadd_if.sv — SystemVerilog interface + modports for `regadd`.
// author: themoddedcube <themoddedcube@gmail.com>
//
// Convention demo (docs/rtl_conventions.md §2): `<mod>_if.sv` bundles a module's
// port group into one interface and names the two endpoints with
// `modport <a>_<b>`, where a/b are the two MODULES the port sits between.
//
// This bus sits between an upstream source (`src`) and the `regadd` core:
//   * modport `src_regadd`  — the SOURCE's view: it DRIVES the operands, READS
//     the result. (Used by testbench / upstream producer.)
//   * modport `regadd_src`  — the REGADD's view: it READS the operands, DRIVES
//     the result. (Used by the DUT.)
// The pair reads a→b = "the a side of the a–b link", so `src_regadd` is the
// src end and `regadd_src` is the regadd end of the same src↔regadd interface.
`ifndef REGADD_IF_SV
`define REGADD_IF_SV

interface regadd_if (
  input logic clk,
  input logic rst_n
);
  import tmpl_pkg::*;

  logic  valid_in;   // operands a/b are valid this cycle
  data_t a;
  data_t b;
  logic  valid_out;  // sum is valid this cycle (latency-aligned)
  sum_t  sum;

  // SOURCE end of the src↔regadd link.
  modport src_regadd (
    input  clk, rst_n, valid_out, sum,
    output valid_in, a, b
  );

  // REGADD (DUT) end of the src↔regadd link.
  modport regadd_src (
    input  clk, rst_n, valid_in, a, b,
    output valid_out, sum
  );

endinterface : regadd_if

`endif  // REGADD_IF_SV
