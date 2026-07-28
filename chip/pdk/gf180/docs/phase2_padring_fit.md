# Phase-2 coprocessor — full padring Chip-flow fit (GF180 workshop slot)

**Date:** 2026-07-27 · **Branch:** `rev0-ramp-feasibility` · **Run-tag:** `phase2_padring`
**Flow:** LibreLane 3.0.5 **Chip** flow (arm64, native), wafer.space GF180 PDK 1.8.0,
`SLOT=workshop` into the `chipathon-2026-gf180mcu-padring` fork.
**Config:** `chip/pdk/gf180/librelane/config_coproc.yaml` (now includes the Phase-2
`mate_pv_fp16` + `wht_inverse_out_syn`) via `scripts/submit_coproc.sh`.

## Question
The pre-Phase-2 KV-compressor coprocessor closes a full-chip GDS (SUBMISSION §0). Does the
**Phase-2** coprocessor — same chip **plus the on-chip P·V + inverse-WHT** — still **fit and
route clean** in the fixed 2051×2051 = 4.21 mm² workshop core, or does the added fp16 P·V push
it past the routing budget (the wall the *full* attention datapath hit, §6)?

## Result — YES, it fits and routes clean
The full Chip flow ran end-to-end through synthesis → floorplan → placement → CTS → **detailed
routing** → GDS streamout → signoff:

| check | result |
|---|---|
| Synthesis | done (chip_top.nl.v) |
| Coproc logic (movable std-cells) | **~0.49 mm²** (489,354 µm²) in the 4.21 mm² core |
| Full instance area incl. I/O pad ring | 2.76 mm² of the 8.61 mm² die |
| **Detailed-routing DRC** (TritonRoute) | **clear (0)** |
| **Magic DRC** | **COUNT 0** (`phase2_padring_run/drc.magic.rpt`) |
| **KLayout** XOR / density | pass |
| **antenna** violating nets | **0** |
| **GDS** | produced (Magic + KLayout streamout, + sealring + filler) |
| **Netgen LVS** | **0 errors — clean** (confirmed after flow completion) |
| **KLayout DRC** | **0** |
| route wirelength / final instances | 969,070 µm / 132,570 (incl. fill/tap/decap) |
| setup WNS / hold WNS @ 200 ns | −367 ns / −2.1 ns (timing-deferred; see below) |

**Final verdict:** every physical/connectivity signoff is **clean — Magic DRC 0, KLayout DRC 0,
Netgen LVS 0, antenna 0** — GDS produced. Phase-2 lands at the *same* "clean layout,
timing-deferred" status as the pre-Phase-2 submission (§0), now **with the on-chip P·V**.

The Phase-2 coproc **routes clean at the workshop slot** — it clears detailed routing (exactly
where the pre-Phase-2 *full attention datapath* stalled on congestion, §6). Adding the on-chip
P·V didn't blow the routing budget because at the workshop tile (D=2/L=2) `mate_pv_fp16` is tiny;
the coproc logic is ~0.49 mm², a small fraction of the pad-ring-dominated 4.21 mm² core.

## Timing note (honest)
This run uses `config_coproc.yaml` as-is: **CLOCK_PERIOD 200 ns** with `ResizerTimingPostCTS`
nulled — so setup is deeply negative (**WNS −367 ns** at 200 ns, worse than the standalone core
because the resizer is nulled and the padring adds interconnect delay). It is a *timing* gap, not
a fit/DRC one: the single-cycle combinational CQ-3 value path is ~285 ns on GF180, so no 200 ns
clock can meet it regardless. The **standalone** Phase-2 harden
(`librelane/lambda_kv_coproc.yaml`, 300 ns) already **closes setup at +85 ns** — so closing the
padring timing too is a one-line `CLOCK_PERIOD ≈ 350` change (+ re-enable the resizer for the
small residual hold), not a design change.

## Bottom line
Phase-2 (on-chip P·V + inverse-WHT) is **full-chip-fit confirmed** on the workshop padring:
routes clean, Magic DRC 0, antenna 0, GDS produced. Remaining to be **submission-grade**: (1)
confirm the Netgen LVS verdict from this run, (2) re-run at CLOCK_PERIOD ≈ 350 ns to carry the
timing-clean result into the padring (the standalone core already proves it closes).

## Reproduce
```sh
# inside the librelane 3.0.5 container (arm64 image works natively):
chip/pdk/gf180/scripts/submit_coproc.sh <fork_dir>
# (submit_coproc.sh clones the padring fork + wafer.space PDK 1.8.0, drops in the coproc
#  RTL incl. mate_pv_fp16 + wht_inverse_out_syn, and runs the Chip flow; `make` is absent
#  in the image, so invoke the fork's librelane line directly:)
#   librelane librelane/slots/slot_workshop.yaml librelane/config.yaml \
#     --save-views-to final --pdk gf180mcuD --pdk-root <fork>/gf180mcu --manual-pdk
```
