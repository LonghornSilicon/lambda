// regadd.sv — a 2-input registered adder. The worked example leaf module.
// author: themoddedcube <themoddedcube@gmail.com>
//
// Convention demo (docs/rtl_conventions.md §4, the SHALL/SHOULD/MAY guide):
//   * one module per file, file named for the module;
//   * widths come from `tmpl_pkg` (imported), knobs from `regadd_params.svh`;
//   * `always_ff` for state, `always_comb` for logic — no bare `always`;
//   * fully reset, so no inferred latches / no X on reset; no `===`, tri-state,
//     or fork/join in RTL.
//
// PORTS: this leaf uses a FLAT port list. The block's `regadd_if` interface
// (include/regadd/regadd_if.sv) declares the same signal bundle + the
// `modport regadd_src` naming — the harness wires this leaf up THROUGH that
// interface. See the doc's "Icarus caveat": Icarus Verilog 12 cannot elaborate
// an interface/modport as a module PORT, and Lambda's open sim flow is
// iverilog+cocotb, so leaves keep flat ports and the interface is the harness
// fabric. Verilator (the lint gate) and LibreLane both accept either form.
//
// Behaviour: sum = a + b, registered, with a `REGADD_LATENCY`-cycle valid
// pipeline so `valid_out`/`sum` stay aligned.
`include "regadd_params.svh"

module regadd
  import tmpl_pkg::*;
(
  input  logic  clk,
  input  logic  rst_n,
  input  logic  valid_in,
  input  data_t a,
  input  data_t b,
  output logic  valid_out,
  output sum_t  sum
);

  // Registered sum. Extra bit (SUM_W) means a+b never overflows.
  sum_t sum_q;
  logic valid_q;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      sum_q   <= '0;
      valid_q <= 1'b0;
    end else begin
      sum_q   <= sum_t'(a) + sum_t'(b);
      valid_q <= valid_in;
    end
  end

  assign sum       = sum_q;
  assign valid_out = valid_q;

  // Latency is a compile-time contract of this module; keep the knob honest.
  // (Elaboration-time check — no runtime cost, lint-clean.)
  initial begin : latency_contract
    if (`REGADD_LATENCY != 1)
      $fatal(1, "regadd models exactly 1 pipeline stage; REGADD_LATENCY=%0d",
             `REGADD_LATENCY);
  end

endmodule : regadd
