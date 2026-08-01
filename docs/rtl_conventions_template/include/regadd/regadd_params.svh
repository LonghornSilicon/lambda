// regadd_params.svh — module-local parameters for `regadd`.
// author: themoddedcube <themoddedcube@gmail.com>
//
// Convention demo (docs/rtl_conventions.md §2): `<mod>_params.svh` holds the
// knobs that belong to ONE module (not the whole block). It is `include`-style
// (loose macros / localparams, `ifndef`-guarded), pulled in with `include`
// where needed and found via a `+incdir+` in the `.f`. Block-wide widths live
// in the shared `tmpl_pkg`, NOT here.
`ifndef REGADD_PARAMS_SVH
`define REGADD_PARAMS_SVH

// Pipeline latency of the registered adder, in clocks. The valid flag is
// delayed by exactly this many cycles to stay aligned with `sum`.
`define REGADD_LATENCY 1

`endif  // REGADD_PARAMS_SVH
