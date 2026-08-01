<!-- Chip-wide settled calls. Append-only; never delete, mark superseded. Format: what · why · date.
     Per-block decisions live in <block>/DECISIONS.md. Seeded from docs/prototypes/DECISIONS.seed.md
     (the 2026-07 work) at monorepo creation 2026-07-22. -->

# DECISIONS — chip-wide (do not re-litigate unless the premise changed)

- **RTL-organization conventions adopted (mirrored tree + interface taxonomy + ordered `.f` +
  lint-gated style)** · borrowed/trimmed from the peer teaching-tapeout repo Purdue-SoCET/atalla to
  make the repo legible for the incoming cohort: (1) mirrored `include↔rtl↔tb` trees sharing a
  per-module subpath so ONE generic target (`make {lint,test} MOD=<mod>`) builds any module by name;
  (2) SV interface taxonomy — `<mod>_if.sv` + shared `<block>_pkg` + `<mod>_params.svh`, `modport
  <a>_<b>` named for the two modules it connects; (3) one ordered per-top `.f` consumed by BOTH sim
  and LibreLane so they never disagree on compile order; (4) a SHALL/SHOULD/MAY style guide ENFORCED
  by a Verilator `--lint-only` CI gate (the enforcement is the point — atalla had the guide, not the
  gate). **ADDITIVE ONLY:** no existing block was reorganized; conventions apply to NEW modules and
  are the migration target for existing ones. Spec + runnable template (`make test MOD=regadd` passes
  under iverilog 12 + cocotb 2.0.1) in `docs/rtl_conventions.md` + `docs/rtl_conventions_template/`;
  structure check gains opt-in advisory `--check-rtl-conventions`; lint CI
  (`.github/workflows/rtl-lint.yml`) ships SOFT (non-blocking) so it can't red-wall proven blocks.
  Migrating existing blocks to the mirrored tree is proposed but deliberately NOT done here. ·
  2026-08-01.
- **RAMP (arXiv 2603.17891) evaluated and REJECTED for Lambda** · both of its ideas fail once
  measured against the chip's real quant. (1) Per-layer weight bit allocation: Qwen2-1.5B layers
  are near-uniform in weight sensitivity (spread 1.17×) → only ~1.6% gain, and it costs +34% MAC
  area (up to W8) that a fixed-W4 chip can't even use. (2) **Scale Folding (SmoothQuant/AWQ): a
  bust** — it showed −24% W4A8 perplexity against a *per-tensor* activation-quant baseline, but
  Lambda uses **per-token INT8 + ChannelQuant KV**, and hardened against that (repo's fp16-exact
  codec) it is **neutral-to-negative at every α** (−3.8% GEMM @ α=0.3, +0.6% end-to-end = noise).
  Per-token quant already absorbs the per-channel outliers SmoothQuant migrates. The fold is
  mathematically lossless but useless here. Only the RL-policy *idea* survives, redirected to the
  per-tile/KV precision axis (the APA line). Full 5-experiment study on branch
  `rev0-ramp-feasibility`: `research/apa-precision-policy/findings/ramp-feasibility.md`. **Meta-lesson:
  measure any quant "win" against the target's real quant granularity.** · 2026-07-27.
- **KV-coprocessor gains an on-chip P·V + inverse-WHT stage ("Phase 2")** · the compress-only
  coprocessor (`lambda_kv_coproc`) now also runs the fp16 P·V (`mate_pv_fp16`, `o_rot=Σ_t A[t]·V̂rot[t]`)
  and the single inverse-WHT (`wht_inverse_out_syn`), so the **host supplies only the attention
  weights A[t]** and the chip returns the attention output o[d] (fp32) over the on-die compressed
  KV — vs. the compress-only chip where the host did all attention math · adds only the P·V MAC
  (~0.5 mm² at full width, tiny at the D=2 workshop tile), NOT the area-hungry mate_qkt+vecu_softmax
  that sink the full-datapath fit — a deliberate area-bounded intermediate between the compress-only
  coprocessor and the full `lambda_acu` datapath · **RTL + functional sim done** (cocotb `test-coproc`,
  5 seeds, on-chip output streamed out bit-identical, rel_err 9e-5–4.4e-4 vs fp64 reference);
  **standalone GF180 harden closes clean** (DRC/LVS/antenna 0, setup +85.1 ns @ 300 ns — fixes the
  §0 submission timing gap, 0.64 mm² at D=2/L=2; `librelane/lambda_kv_coproc.yaml`). **Full padring
  Chip flow now CLOSED (2026-07-28):** fits + routes clean (logic ~0.49 mm² in the 4.21 mm² core),
  DRC/LVS/antenna 0, and **setup closes at all 9 corners** (ss_125C +9.66 ns, tt +165, ff +234) at
  350 ns + a 25 ns setup-slack-margin. Diagnosis: clock bump alone plateaued (a looser clock made ss
  *worse* — OpenROAD optimizes the nom corner and recovers area at the loose target; the setup-margin
  is what closed ss). Phase 2 is full-chip submission-grade · 2026-07-27/28.
- **Tapeout = SSCS Chipathon 2026 on GF180MCU** (LibreLane multi-macro padring), NOT Sky130 · the
  2026 shuttle PDK is GF180 · 2026-07-21. Sky130 stays as the flagship/dev-vehicle proof.
- **Tapeout boundary = the decode attention datapath** (Q·Kᵀ→softmax→P·V + KVE + TIU + ACU gate) ·
  it's the coherent completion of the RTL we actually built; projections/FFN GEMMs were never RTL
  and run off-chip for the shuttle · 2026-07-21.
- **Repo structure = monorepo `lambda`, block-major, auto-mirror per block** · one source of truth,
  self-contained blocks, standalone mirror repos with no drift · 2026-07-22. See
  `docs/repo_reorg_plan.md`.
- **Online-softmax citation = Milakov & Gimelshein 2018**, not FlashAttention-3 · the recurrence
  predates FA; FA added the tiling · 2026-07-21.
- **Commit identity = `themoddedcube@gmail.com`** via `git -c` · other emails don't link to the
  GitHub account · 2026-07-20.

## Migration log (this monorepo)
- **kve/ and tiu/ imported with history via `git subtree add`** (rtl+master unioned per block) ·
  2026-07-22. rtl was authoritative (all RTL/openlane + current docs); master contributed its
  unique docs/analysis files; shared-doc conflicts resolved in favor of rtl.
- **ACU import HELD** · `attention-compute-unit` (Sky130 sign-offs) and `chipathon-lambda-acu`
  (vecu_softmax re-harden) were mid-flight · `acu/` and `chip/pdk/gf180/` are documented
  placeholders with TODOs; ACU-level decisions parked in `acu/DECISIONS.md` · 2026-07-22.
  · **SUPERSEDED — ACU import DONE 2026-07-22** (`edaaa41`): `acu/{mate,vecu,precision_controller}`
  imported block-major with real `rtl/ sw/ pdk/` sign-off results (all 5 tiles Sky130-signed);
  `chip/pdk/gf180/` holds real content (LibreLane configs, real `gf180mcu_fd_ip_sram` macro, GLS
  report), not placeholders; `acu/DECISIONS.md` now holds settled calls. Root README/AGENTS state
  "Imported; all 5 tiles Sky130-signed."
- **chip-level content from `architecture` brought as a curated copy** (partial/selective import —
  cosim → `chip/verif/`, key docs → `docs/`), not a subtree · subtree add is whole-tree and this
  was a selective slice · 2026-07-22.
- **kve/ and tiu/ PDK dirs normalized to the block-major `pdk/{sky130,gf180}/` convention** (match
  ACU) · every block now has an identical `sw/ rtl/ pdk/ docs/ research/` shape · 2026-07-23.
  `kve/openlane`→`kve/pdk/sky130/openlane`, `tiu/openlane`→`tiu/pdk/sky130/openlane`; the per-block
  GF180 configs left in `chip/pdk/gf180/librelane/` moved into their blocks
  (`kve/pdk/gf180/librelane/{kve,kve_store_gf180}.yaml`+`pdn_cfg_sram.tcl`, the `kve_gf180_sram`
  real-SRAM wrapper → `kve/pdk/gf180/`, `token_importance_unit.yaml`→`tiu/pdk/gf180/librelane/`).
  `chip/pdk/gf180/` keeps only integration/chip assets (PROVENANCE/README/SUBMISSION/docs/scripts/tb
  + `chip/rtl/`). All history-preserving `git mv`; moved-config `VERILOG_FILES` now resolve to the
  block's own `rtl/` (this also fixed a latent bug: `kve.yaml` had pointed at `chip/verif/blocks/kve/`
  which was missing kv_cache_engine/sram_controller/kv_sram.sv); `scripts/harden.sh` now locates a
  block's config by macro name.
