# Lambda RTL organization conventions

> Status: **adopted 2026-08-01** (see root `DECISIONS.md`). **Additive** — these
> conventions apply to **new** modules and are the *target* for existing blocks;
> the proven, timing-closed RTL in `src/blocks/{kve,tiu,acu,…}` is **not** being
> reorganized under this doc. Migration of an existing block is a separate,
> opt-in effort (see [§6](#6-migration--enforcement-posture)).

These conventions are borrowed and trimmed from the peer teaching-tapeout repo
**Purdue-SoCET/atalla** and adapted to Lambda's monorepo + open-PDK flow
(iverilog + cocotb + yosys + LibreLane). The goal is **legibility for a large
incoming cohort**: a new member should be able to find any module's interface,
implementation, and testbench by name, build it with one generic command, and
know the house style — without reading a bespoke Makefile per block.

A **runnable worked example** of everything here lives in
[`rtl_conventions_template/`](./rtl_conventions_template/) (`make test MOD=regadd`
is verified passing under Icarus 12 + cocotb 2.0.1).

The four conventions:

1. [Mirrored `include ↔ rtl ↔ tb` tree + generic build](#1-the-mirrored-tree--generic-build-the-big-one)
2. [SV interface taxonomy (`_if` / `_pkg` / `_params`, `modport a_b`)](#2-interface-taxonomy)
3. [Per-top ordered `.f` filelists (one file, sim = harden)](#3-per-top-ordered-f-filelists)
4. [SHALL/SHOULD/MAY coding style, enforced by a Verilator lint gate](#4-rtl-coding-style-shallshouldmay--enforced)

---

## 1. The mirrored tree + generic build (the big one)

**Rule.** Within a block's `rtl/` area, a module `<mod>` occupies the **same
subpath** in three parallel trees:

```
<block>/rtl/
├── include/<mod>/     # what the module PRESENTS: interface + params
│   ├── <mod>_if.sv
│   └── <mod>_params.svh
├── rtl/<mod>/         # what the module IS: the implementation
│   └── <mod>.sv
└── tb/<mod>/          # how the module is PROVEN: its testbench
    ├── <mod>_tb_top.sv     # (sim-only harness, if the sim needs one)
    └── test_<mod>.py       # cocotb, self-checking, multi-seed
```

The **shared subpath** (`<mod>/`, and deeper: `<mod>/<subunit>/`) is the whole
trick. Because `include/`, `rtl/`, and `tb/` agree on it, a **single generic
build target** can locate every artifact for a module from just its **name**:

```
make test MOD=<mod>     # sim  tb/<mod>/test_<mod>.py against rtl/<mod>/<mod>.sv
make lint MOD=<mod>     # lint the module's design filelist
```

No per-module Makefile edits, ever. Adding a module = drop files into the three
mirrored subpaths + add one filelist. Compare atalla's `make test folder=…`
(keyed on the shared folder); Lambda keys on the **module name** `MOD=…` because
our filelists are per-top and named for the top.

### Why this specific shape

* **Find-by-name.** A newcomer asked "where's the softmax unit's interface?"
  answers themselves: `include/vecu_softmax/`. Implementation? `rtl/vecu_softmax/`.
  Test? `tb/vecu_softmax/`. No tribal knowledge, no `grep`.
* **Separation of concerns maps to directories.** *Presents / is / is-proven* are
  three real audiences (integrators read `include/`, implementers read `rtl/`,
  reviewers read `tb/`). Mirroring makes "the interface changed but the TB
  didn't" a visible, reviewable diff in parallel trees.
* **Generic tooling scales to a cohort.** One Makefile the whole team learns once.
  CI iterates `filelists/*.f` — every module is lint-checked and sim-able the same
  way, so a 40-person cohort doesn't produce 40 bespoke build flows.
* **Hardening reuses the same map.** The `.f` (convention #3) lists
  `include/<mod>/…` then `rtl/<mod>/…`; LibreLane consumes the identical file, so
  the physical flow and the sim flow never drift on sources or order.

### Worked directory example (from the template)

```
docs/rtl_conventions_template/
├── include/
│   ├── tmpl_pkg.svh            # shared BLOCK package (not per-module)
│   └── regadd/
│       ├── regadd_if.sv        # interface + modports
│       └── regadd_params.svh   # module-local knobs
├── rtl/
│   └── regadd/
│       └── regadd.sv           # the implementation (one module per file)
├── tb/
│   └── regadd/
│       ├── regadd_tb_top.sv    # flat-pin cocotb harness (sim-only)
│       └── test_regadd.py      # cocotb: self-checking, multi-seed
├── filelists/
│   └── regadd.f                # ordered: incdirs → pkg → if → leaf
├── Makefile                    # generic lint/test keyed on MOD
└── sim.mk                      # cocotb wiring included by `make test`
```

Note the one file that is **not** per-module: `include/<block>_pkg.svh` sits at the
`include/` root because it is **block-wide** (shared by every module). Everything
else lives under the module's subpath.

### Generic Make mechanics

The generic target does three things, all from `MOD`:

1. Resolve the module's ordered filelist: `filelists/$(MOD).f`.
2. Parse it into (a) include dirs and (b) ordered source files (order preserved).
3. Hand sources+incdirs to the tool — cocotb's `Makefile.sim` for `test`,
   `verilator --lint-only` for `lint`.

The essential parse (see `sim.mk`):

```make
FLIST_CLEAN := $(shell grep -v '^//' $(FLIST) | grep -v '^[[:space:]]*$$')
FL_INC      := $(filter     +incdir+%,$(FLIST_CLEAN))   # include dirs
FL_SRCS     := $(filter-out +incdir+%,$(FLIST_CLEAN))   # ordered sources
```

`filter`/`filter-out` **preserve list order**, so the `.f`'s compile order is
honored. For sim, the harness `tb/$(MOD)/$(MOD)_tb_top.sv` is appended (it is
sim-only and deliberately absent from the `.f`).

> **Toolchain gotcha (recorded so nobody re-hits it):** Icarus Verilog 12 on the
> LHS/Spark boxes rejects a bare `+incdir+dir` on the **command line** (it tries
> to open it as a file), but accepts it inside a `-c` **command file**. So the
> generic Makefile translates `+incdir+X → -IX` for the cocotb/Icarus path, while
> the `.f` keeps `+incdir+` (valid for `iverilog -c` and `verilator -f`).

---

## 2. Interface taxonomy

Three file kinds, three jobs. Every one carries an **author-email header** and an
`` `ifndef `` include guard.

| File | Kind | Holds | Guard |
|------|------|-------|-------|
| `<block>_pkg.svh` | SV `package` | block-wide typedefs + widths, imported everywhere | `` `ifndef <BLOCK>_PKG_SVH `` |
| `<mod>_if.sv` | SV `interface` | one module's port bundle + `modport`s | `` `ifndef <MOD>_IF_SV `` |
| `<mod>_params.svh` | include header | module-local `` `define ``/localparams | `` `ifndef <MOD>_PARAMS_SVH `` |

**`<block>_pkg.svh` — one shared package per block.** Widths and typedefs that more
than one module agrees on live here **once**. Modules `import <block>_pkg::*;`; they
never re-declare a shared width locally. A width change happens in exactly one file.
It is a real `package` (compiled first in every `.f`), not a loose header.

**`<mod>_if.sv` — the module's port bundle.** Bundling ports into an interface makes
a module's contract a single named object. It declares the signals plus **modports**
naming each endpoint's view.

**`modport <a>_<b>` naming — named for the two modules the port connects.** A modport
is one *endpoint's view* of an interface that sits between module `a` and module `b`.
Name it `<a>_<b>` reading "the `a` end of the `a`↔`b` link". A bus between a source
and the `regadd` core therefore declares:

```systemverilog
modport src_regadd (input clk, rst_n, valid_out, sum, output valid_in, a, b); // source's view
modport regadd_src (input clk, rst_n, valid_in, a, b, output valid_out, sum); // regadd's view
```

For a manager/subordinate link, that is `modport mgr_sub` / `modport sub_mgr`
(Lambda uses **manager/subordinate**, not master/slave — see §4). The pair-naming
tells a reader, at the port, *which two modules this wire sits between and which
end this is* — far more legible than a bare `modport in`/`out`.

**`<mod>_params.svh` — module-local knobs.** Parameters that belong to **one** module
(pipeline depth, a local FIFO size) go in an `` `ifndef ``-guarded header, `` `include ``d
where needed and found via a `+incdir+` in the `.f`. Do **not** put block-wide widths
here — those are the package's job.

> **Icarus caveat (see §1 and the template README).** Icarus 12 cannot elaborate an
> interface/modport as a module **port**. Lambda's open sim is iverilog+cocotb, so
> real leaves use **flat ports** with the interface as the **harness fabric**;
> Verilator/LibreLane accept modport ports if a block targets those flows. The
> `_if.sv` + `modport a_b` taxonomy is still authored for every module — it is the
> reviewed contract regardless of which sim consumes it.

---

## 3. Per-top ordered `.f` filelists

**Rule.** Each synthesizable top has **one** filelist, `filelists/<top>.f`, listing
its sources in **dependency order**: include dirs → **packages** → interfaces →
leaf modules → **top**. That **one file is consumed by BOTH** the simulator and the
hardening flow, so sim and synthesis can never disagree on which files compile or in
what order.

```
// filelists/regadd.f — ordered DESIGN filelist for the `regadd` top.
+incdir+include
+incdir+include/regadd
include/tmpl_pkg.svh            // packages first (compiled once, imported)
include/regadd/regadd_if.sv     // interfaces (depend on packages)
rtl/regadd/regadd.sv            // leaf / top (depends on pkg + if + params)
```

Same **content**, two invocations:

```bash
iverilog -g2012 -c filelists/regadd.f      # sim (Icarus command file)
verilator --lint-only  -f filelists/regadd.f   # lint / hardening front-end
```

Both tools accept `//` comments and `+incdir+` inside the file. Rules:

* **Design-only.** The `.f` lists synthesizable RTL. Sim-only harnesses
  (`*_tb_top.sv`) are added by the Makefile, never by the `.f`, so hardening never
  sees testbench code.
* **Order is load-bearing.** Packages first (everything imports them); a module
  after the interface/params it depends on. The order in the file *is* the compile
  order — do not rely on the tool to reorder.
* **One `.f` per top.** A block with three hardenable tops has three filelists.

---

## 4. RTL coding style (SHALL/SHOULD/MAY) — enforced

Trimmed from atalla's style guide. The **enforcement** is the point: a
**Verilator `--lint-only` CI gate** (`.github/workflows/rtl-lint.yml`) runs on
changed RTL. atalla *had* the guide but not the gate; Lambda ships both. Keywords
per RFC 2119.

### SHALL (lint-enforced / reviewer-blocking)

* **SHALL** be **Verilator lint-clean** (`--lint-only -Wall`), no waivers without a
  `/* verilator lint_off <RULE> */` + a one-line reason.
* **SHALL** use `always_ff` for sequential logic and `always_comb` for
  combinational logic. **No bare `always`** in RTL.
* **SHALL NOT** infer latches — every `always_comb` output assigned on every path
  (default assignments at the top).
* **SHALL** fully reset all state; **no X on reset**.
* **SHALL** be **one module per file**, the file named for the module
  (`<mod>.sv` contains `module <mod>`).
* **SHALL NOT** use `fork/join`, tri-state (`z`) logic, or `===`/`!==` in
  **synthesizable** RTL (`===` is fine in TBs). No `#` delays in RTL.
* **SHALL** encode FSM states as an **`enum`** (typed states), not bare
  `localparam` bit patterns.
* **SHALL** use **manager/subordinate** (`mgr`/`sub`) naming, never master/slave.
* **SHALL** carry an **author-email header** comment (`// author: name <email>`).

### SHOULD (reviewer-expected)

* **SHOULD** source widths from the block `_pkg` and knobs from `_params.svh`, not
  magic numbers.
* **SHOULD** name signals `snake_case`, active-low with `_n` (`rst_n`), pipeline
  stages with a consistent suffix (`_q` for registered).
* **SHOULD** keep one clock + one reset per module where practical; cross-domain
  crossings get an explicit synchronizer module.
* **SHOULD** connect modules through their `<mod>_if` interface + a `modport`.

### MAY (allowed, at author discretion)

* **MAY** use generate loops / parameterization for width- or lane-scaling.
* **MAY** add `` `ifdef ``-guarded assertions / debug that are stripped for
  hardening.

### Testbench rules

* TBs **SHALL** be **self-checking** — assert against an **independent golden**.
  Lambda's golden is the block's **Python reference model** under
  `sw/reference_model/` (the spec). Import it; do **not** re-derive the golden
  inside the TB.
* TBs **SHALL** run **multiple seeds** (a single-seed pass is not a pass); a failure
  **SHALL** print the seed + the diverging vector.
* TBs **SHOULD** be cocotb (`test_<mod>.py`) driving the module named `<mod>`.

---

## 5. Quick checklist for a new module `<mod>` in block `<block>`

- [ ] `include/<mod>/<mod>_if.sv` — interface + `modport <a>_<b>` pairs, guarded, authored.
- [ ] `include/<mod>/<mod>_params.svh` — module-local knobs, guarded.
- [ ] widths/typedefs it shares live in `include/<block>_pkg.svh` (not re-declared).
- [ ] `rtl/<mod>/<mod>.sv` — one module, `always_ff`/`always_comb`, fully reset, enum FSM.
- [ ] `tb/<mod>/test_<mod>.py` — cocotb, imports the Python golden, multi-seed.
- [ ] `filelists/<mod>.f` — ordered (pkg → if → leaf), no TB files.
- [ ] `make lint MOD=<mod>` clean; `make test MOD=<mod>` passes.
- [ ] docs + `DECISIONS.md` updated in the SAME PR (root lab-notebook rule).

---

## 6. Migration + enforcement posture

* **New modules:** follow this doc.
* **Existing blocks (kve/tiu/acu/…):** **not** reorganized by this doc. They are
  timing-closed and their build flows work; a forced move would break them. Migrating
  a block to the mirrored tree is a **separate, opt-in** task, done per-block with its
  own sign-off reproduced.
* **Structure check:** `scripts/check_block_structure.py --check-rtl-conventions` adds
  an **advisory (warn-only)** report on interface-taxonomy presence + the mirrored
  subpaths. It does **not** fail existing blocks. A future `--strict-rtl-conventions`
  can make it blocking once blocks have migrated.
* **Lint gate:** `.github/workflows/rtl-lint.yml` runs Verilator `--lint-only` on
  changed RTL. It starts **non-blocking** (`continue-on-error: true`) so it does not
  red-wall existing PRs; flip the documented switch to make it blocking once the tree
  is lint-clean.
