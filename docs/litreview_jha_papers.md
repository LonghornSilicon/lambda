# Lit review — Saurabh Jha's three papers (call prep)

**Date:** 2026-07-27 · **Purpose:** pre-read + call agenda for the sponsor call with
**Saurabh Jha**, who sent these three papers and claims an (unpublished) "silicon-agnostic
compiler" LHS could use for the Lambda chip. **Branch:** `rev0-ramp-feasibility` (compiler work).

All three are 2026 arXiv preprints, none peer-reviewed, **Jha is last/co-author on each**.
Read on their own merits + mapped to the Lambda repo. Companion experimental work:
`research/apa-precision-policy/findings/ramp-feasibility.md` (RAMP, measured).

---

## One-paragraph framing

None of the three *is* a silicon/RTL compiler; together they're an **ML-inference software
stack** — a graph compiler for NPUs (Forge-UGC), a GPU serving runtime (StreamServe), and a
weight-quant policy (RAMP). "Silicon-agnostic," as substantiated by this literature, means
**portable across ML-accelerator ISAs via software backends**, not across PDKs/nodes. So for
Lambda's RTL→GDS tapeout they are **not** on the critical path — but two of them land squarely on
layers Lambda *will* need (a model→chip compiler; a host speculative-decode runtime), and the
call should probe whether Jha's tool fills the model→chip gap or is CUDA/vendor-locked.

---

## Paper 1 — Forge-UGC (arXiv 2604.16498) · the "compiler" · **most relevant**

**What it is.** A four-phase FX-graph compiler: `torch.export` capture → 6 optimization passes
(DCE/CSE/const-fold/**attention-fusion**/op-fusion/layout) → typed **NPUIR** (vreg + device +
callable) → liveness + linear-scan buffer allocation + device-affinity scheduling. Its "backend"
is **dispatch to Intel's NNFactory runtime**; its output is a Python executor object, not a bare
instruction image. Validated on **one** device (Intel AI Boost NPU).

**Steal (weeks-level win):** the Phase-1 front-end (torch.export + tied-weight `id()` resolution);
the composable timed **pass framework**; the attention **pattern-matcher** (but *invert* the
rewrite — Lambda expands attention into a tiled `ISSUE_MAT_E → ISSUE_VEC_U(online-softmax) →
ISSUE_MAT_E(P·V)` loop, not collapse-to-SDPA); the typed-IR + linear-scan *shape* for a "LambdaIR".

**Does NOT transfer (the hard 70%):** Phase-4 codegen (~0% — Lambda has no vendor runtime, must
emit a 32-bit LSU **microcode image**); the allocator (manages *host tensor slots*, not the chip's
*typed* SRAM — kv_scratchpad ≠ activation_buffer — and the KV cache is *persistent*, not
liveness-bounded; DMA is net-new); device-affinity scheduling (no-op for single-device decode);
**quantization** (Forge-UGC is fp16; Lambda is W4A8 + ChannelQuant + per-tile INT8/FP16 gate).

**Repo blocker:** the **LSU is a spec-only stub — no RTL / ISA headers / assembler yet**, so a
backend is also an ISA co-design effort.

**Verdict:** don't fork it as *the* compiler. Lift its front-end + pass framework + IR shape; build
a bespoke **Lambda backend** (model → CSR config + LSU microcode + KV blob), ~**4–6 months** for
one engineer; hardest part = attention→tile lowering (GQA/RoPE/online-softmax/precision-gate/TIU
side-channel), the exact part Forge-UGC delegates to NNFactory. **Rating: High** (fills the
model→chip gap Lambda has only specced in `docs/compiler_programming_guide.md`).

## Paper 2 — StreamServe (arXiv 2604.09562) · serving runtime · **context + host runtime**

**What it is.** A GPU-cluster serving framework: prefill/decode **disaggregation** across GPU pairs
+ a metric-aware router (FlowGuard) + **SpecuStream**, an adaptive speculative-decoding controller
(acceptance-gradient flow → speculation depth → inverse micro-batch, 500 ms closed loop).

**Relevance.** (1) *Validates decode-specialization at the workload level* — its ablation "monolithic
= 12.8× worse latency" is a clean pitch soundbite, and Lambda is the hardware limit case of that
split. (2) **SpecuStream is a concrete reference design for the host speculative coordinator** Lambda
already lists as a ~1.5–2× lever: host runs the draft model, **Lambda is the verify engine**.

**Honest caveats.** The 11–18× headline bundles disaggregation *with* spec-decoding vs a **no-spec
vLLM** baseline; they **don't** run DistServe/Sarathi despite framing against them. Cite for
"disaggregation is a real regime," never as a benchmark. GPU/NVLink/LLaMA-2-7B-fp16 — a different
point than Lambda's W4A8/Qwen2-1.5B.

**RTL-adjacent implications** (roadmap, not forced): variable `verify_len` (multi-token verify),
**KV commit/rollback** in the MSC block table + TIU (the one real µarch change), accepted-count
status CSR, draft-token I/O over HIF. **Verdict:** don't change core RTL for this paper; adopt
SpecuStream's control law for the eventual host runtime; scope the small spec-decode-ready CSR/MSC
feature set. **Rating: Low-Medium** (context + future host runtime).

## Paper 3 — RAMP (arXiv 2603.17891) · mixed-precision quant · **evaluated, mostly closed**

**What it is.** RL (SAC) per-layer **weight** bit-width allocation under a budget + **Scale Folding**
(SmoothQuant/AWQ outlier migration). **We measured it end-to-end on real Qwen2-1.5B** — see
`findings/ramp-feasibility.md`. Results:

- **Per-layer allocation → DEAD** for Lambda. Silicon: +34% MAC area (up to W8). Software: layers
  too uniform (1.17× sensitivity spread) → only 1.6% error reduction, ~0 bit saving; and a fixed-W4
  chip can't spend *more* bits anyway. Dead on host and chip.
- **Scale Folding → DEAD for Lambda (hardened).** It *looked* like a free win (−24% W4A8 PPL) but
  that was vs a **per-tensor** activation-quant baseline. Hardened against Lambda's **actual per-token
  INT8 + ChannelQuant KV** (repo's fp16-exact codec), it is **neutral-to-negative at every α**
  (−3.8% on the GEMM @ α=0.3, +0.6% end-to-end = noise; worse at other α). Per-token quant already
  absorbs the outliers SmoothQuant migrates. The fold is lossless (correct) but useless here. Earlier
  "add it" recommendation **retracted**; the pass stays as a documented negative result.
- **RL-policy methodology → redirect** to the per-tile/KV axis (the existing APA line), where
  diversity is real (0→81% fp16/layer), not weights.

**Rating: Low.** RAMP is fully closed for Lambda — allocation and Scale Folding both dead once
measured against the chip's real quant granularity. Only the RL-policy *idea* (redirected) survives.

---

## The call — how to run it

**The single sharpest question** (Forge-UGC Q1/Q3): *"Your published compiler emits NPU instruction
streams via NNFactory. Does your silicon-agnostic IR separate op-semantics from dispatch, so a
backend can emit a raw microcode image + CSR blob and tile below the dispatch boundary — or is it
locked to a vendor runtime? Can it target a custom no-standard-ISA datapath like our LSU?"* — this
one answer tells you whether his tool fills the model→chip gap or is orthogonal.

**Follow-ups by paper:**
1. *(Forge-UGC)* Allocator: can it model typed/fixed-capacity SRAM spaces + a *persistent* KV cache
   outside the live-interval model + explicit DMA to LPDDR5X?
2. *(Forge-UGC)* Quantization: how much quant-aware compilation lives in the IR (per-tensor codec
   tiers, per-channel scales, quantized serialization) vs delegated to the vendor runtime?
3. *(Forge-UGC)* For a target with no backend, no runtime, and an ISA still in flux — what minimum
   *stable contract* does your backend module need from us (frozen opcode set? C-ABI assembler?)?
4. *(StreamServe)* Would your stack treat a **decode-attention-only ASIC** as the verify engine, and
   what KV commit/rollback semantics does the runtime expect on rejection?
5. *(StreamServe)* Does the disaggregation win survive when the decode device is non-GPU over
   HIF/SPI/PCIe (far below NIXL P2P bandwidth)? How much of the headline is spec-decoding vs the split?
6. *(RAMP)* Can the per-layer policy drive our **per-tile INT8/FP16 gate** + KV-codec tiers (the axis
   with real diversity), with the hardware/latency cost modeled — not just offline weight PTQ?

**Bottom line to land:** two of the three papers map onto layers we're already building — Forge-UGC
is the *shape* of the model→chip compiler we've specced but not built (lift its front-end, build a
bespoke ~4–6 mo backend), and StreamServe's SpecuStream is the reference for our host speculative
coordinator. RAMP is mostly closed (Scale Folding is a cheap free extra). We don't need his tool to
proceed — but if his IR can emit bare microcode and tile below dispatch, it could accelerate the
Lambda-backend build; if it's vendor-locked, it's orthogonal to the tapeout.
