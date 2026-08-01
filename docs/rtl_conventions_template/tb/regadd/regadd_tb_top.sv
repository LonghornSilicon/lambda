// regadd_tb_top.sv — flat-pin cocotb harness that routes the `regadd` DUT
// THROUGH the `regadd_if` interface bundle.
// author: themoddedcube <themoddedcube@gmail.com>
//
// cocotb's TOPLEVEL must be a MODULE and it drives top-level pins directly, so
// this harness exposes flat pins. Internally it instantiates `regadd_if bus`
// (the block's interface — the convention artifact) and connects the leaf
// through the bus members, demonstrating the interface as the connection
// fabric. (Icarus 12 supports interface INSTANTIATION + member access; it does
// not support interface/modport module PORTS — see the doc's Icarus caveat —
// which is why the leaf's own ports are flat and the bundle lives here.)
// This is a SIM-only file: it is NOT in regadd.f, so hardening never sees it.
module regadd_tb_top #(
  parameter int unsigned P_DATA_W = 16,  // mirrors tmpl_pkg::DATA_W
  parameter int unsigned P_SUM_W  = 17   // mirrors tmpl_pkg::SUM_W
) (
  input  logic                clk,
  input  logic                rst_n,
  input  logic                valid_in,
  input  logic [P_DATA_W-1:0] a,
  input  logic [P_DATA_W-1:0] b,
  output logic                valid_out,
  output logic [P_SUM_W-1:0]  sum
);

  // The block interface as the harness fabric (modports declared inside it).
  regadd_if bus (.clk(clk), .rst_n(rst_n));

  // Flat pins -> interface (the src end drives operands).
  assign bus.valid_in = valid_in;
  assign bus.a        = a;
  assign bus.b        = b;

  // DUT connected through the interface members.
  regadd u_regadd (
    .clk       (bus.clk),
    .rst_n     (bus.rst_n),
    .valid_in  (bus.valid_in),
    .a         (bus.a),
    .b         (bus.b),
    .valid_out (bus.valid_out),
    .sum       (bus.sum)
  );

  // Interface -> flat pins (read the regadd end's results).
  assign valid_out = bus.valid_out;
  assign sum       = bus.sum;

endmodule : regadd_tb_top
