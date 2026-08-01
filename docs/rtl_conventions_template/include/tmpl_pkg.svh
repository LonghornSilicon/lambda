// tmpl_pkg.svh — shared block package for the `tmpl` example block.
// author: themoddedcube <themoddedcube@gmail.com>
//
// Convention demo (docs/rtl_conventions.md §2): ONE shared `<block>_pkg.svh`
// per block holds the block-wide typedefs / widths that more than one module
// agrees on. Modules `import tmpl_pkg::*;` — they never re-declare these widths
// locally, so a width change happens in exactly one place. This file is a real
// SystemVerilog `package` (compiled once, first in every `.f`), NOT an
// `include`-style header of loose `localparam`s.
`ifndef TMPL_PKG_SVH
`define TMPL_PKG_SVH

package tmpl_pkg;

  // Block-wide operand width. Every datapath module in `tmpl` speaks this.
  parameter int unsigned DATA_W = 16;

  // Sum width: one extra bit so a full-scale a+b never overflows.
  parameter int unsigned SUM_W = DATA_W + 1;

  // Operand / result typedefs — modules use these names, not raw `logic [..]`.
  typedef logic [DATA_W-1:0] data_t;
  typedef logic [SUM_W-1:0]  sum_t;

endpackage : tmpl_pkg

`endif  // TMPL_PKG_SVH
