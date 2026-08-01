# `rtl_conventions_template` — a worked example of the Lambda RTL conventions

This is a **self-contained, runnable** demonstration of the four RTL-organization
conventions in [`../rtl_conventions.md`](../rtl_conventions.md). It is a *template
/ teaching artifact* — it lives under `docs/`, touches **no real block**, and is
safe to copy when starting a new module.

The example module is **`regadd`**: a 2-input, 16-bit **registered adder** with a
1-cycle valid pipeline. Trivial on purpose — the point is the *layout*, not the DSP.

## The mirrored tree (convention #1)

Three parallel trees share the **exact same `<mod>/` subpath**, so one generic
target builds any module by name:

```
docs/rtl_conventions_template/
├── include/
│   ├── tmpl_pkg.svh              # shared block package (widths/typedefs) — convention #2
│   └── regadd/                   # ── subpath "regadd" ──┐
│       ├── regadd_if.sv          #   interface + modports │  (interface / params
│       └── regadd_params.svh     #   module-local knobs   │   for the regadd module)
├── rtl/
│   └── regadd/                   # ── same subpath ───────┤
│       └── regadd.sv             #   the implementation    │
├── tb/
│   └── regadd/                   # ── same subpath ───────┘
│       ├── regadd_tb_top.sv      #   flat-pin cocotb harness (sim-only)
│       └── test_regadd.py        #   self-checking, multi-seed cocotb test
├── filelists/
│   └── regadd.f                  # ordered design filelist (sim + harden share it) — convention #3
├── Makefile                      # generic `make lint/test MOD=<mod>`
└── sim.mk                        # cocotb wiring for `make test`
```

To add a module `foo`: create `include/foo/`, `rtl/foo/foo.sv`, `tb/foo/`, and
`filelists/foo.f`. No Makefile edits — `make test MOD=foo` just works.

## Run it

```bash
# from this directory, with cocotb + iverilog on PATH
make help                # list discovered modules
make test MOD=regadd     # cocotb sim (Icarus), self-checking, multi-seed
make lint MOD=regadd     # verilator --lint-only (skips cleanly if verilator absent)
```

`make test MOD=regadd` is **verified passing** here (Icarus Verilog 12.0 +
cocotb 2.0.1): 4 seeds, bit-exact vs a Python golden.

### Icarus caveat (important, and honest)

**Icarus Verilog 12 cannot elaborate a SystemVerilog interface/modport as a module
PORT** (it *does* support interface *instantiation* + member access). Lambda's open
sim flow is **iverilog + cocotb**, and the real blocks (kve/tiu/…) use **flat leaf
ports** for exactly this reason. So in this template:

* `regadd.sv` (the leaf that actually simulates) has **flat ports**, widths pulled
  from `tmpl_pkg`;
* `regadd_if.sv` ships the **interface + `modport regadd_src`/`src_regadd`** as the
  convention artifact, and `regadd_tb_top.sv` wires the leaf **through** an
  instantiated `regadd_if` bus — so the interface is genuinely exercised in sim.

**Verilator** (the lint gate) and **LibreLane/yosys** both accept modport *ports*,
so a block that targets those flows may put the interface directly on the leaf port
list. Choose per your sim: interface-on-port needs Verilator-backed cocotb; the
iverilog flow keeps flat leaf ports + the interface as harness fabric.

## What each file demonstrates

| File | Convention |
|------|-----------|
| `include/`, `rtl/`, `tb/` sharing `regadd/` | #1 mirrored tree + generic build |
| `tmpl_pkg.svh` (`package`, imported) | #2 shared `<block>_pkg` |
| `regadd_if.sv` (`modport src_regadd` / `regadd_src`) | #2 `<mod>_if` + `modport a_b` naming |
| `regadd_params.svh` (`ifndef`-guarded header) | #2 `<mod>_params` |
| `filelists/regadd.f` (pkg → if → leaf) | #3 one ordered `.f` for sim + harden |
| `regadd.sv` (`always_ff`, full reset, one module/file) | #4 SHALL/SHOULD/MAY style |
| `test_regadd.py` (asserts vs golden, multi-seed) | #4 self-checking TB |
