# RAMP feasibility for Lambda — silicon cost vs software benefit

**Date:** 2026-07-27 · **Author:** Chaithu Talasila · **Branch:** `rev0-ramp-feasibility`
**Paper:** RAMP — *Reinforcement Adaptive Mixed-Precision Quantization for Efficient
On-Device LLM Inference* (Gautam & Jha, arXiv 2603.17891), sent by sponsor Saurabh Jha
as call pre-reading.
**Figure:** `analysis/figures/ramp_feasibility.png` (regen: `make_ramp_figures.py`).

## Question
Is RAMP worth integrating into Lambda — **on chip** (silicon) or **on host** (baked into
the compiler at build time)? RAMP has two separable ideas: (1) per-layer **weight
bit-width allocation** via an RL policy, and (2) **Scale Folding** (SmoothQuant/AWQ-style
migration of activation outliers into weights). We evaluated both on **real Qwen2-1.5B**.

## TL;DR verdict (updated after hardening — see Experiment 5)
| RAMP idea | On chip | On host / compiler | Verdict |
|---|---|---|---|
| **Per-layer weight bit allocation** | +34% MAC area (up to W8) | can't exploit on fixed-W4 chip | **DEAD** |
| **Scale Folding** | n/a (it's offline) | **neutral-to-negative under Lambda's real per-token A8 + ChannelQuant** (the −8/−24% was a *per-tensor-quant artifact*) | **DEAD for Lambda** |
| RL-policy *methodology* | — | redirect to per-tile/KV axis (the APA line) | reuse elsewhere |

**Bottom line (post-hardening):** **RAMP is fully closed for Lambda.** Per-layer allocation is
dead (layers too uniform + fixed-W4 chip). Scale Folding *looked* like a free win (−24% W4A8 PPL)
but that was measured against a **per-tensor** activation-quant baseline; hardened against Lambda's
**actual per-token INT8 + ChannelQuant KV** it is **neutral-to-negative at every α** (Experiment 5)
— per-token quant already absorbs the activation outliers SmoothQuant migrates, so folding only
makes the W4 weights harder. The fold is mathematically correct (lossless, Δ=0.0000%), just useless
here. **Retracted:** the earlier "implement Scale Folding as a weight-prep pass" recommendation.
The pass code stays as a documented negative result. Only the RL-policy *idea* survives, redirected
to the per-tile/KV precision axis (the existing APA line).

---

## Experiment 1 — silicon cost of variable weight precision
RAMP's allocation requires the weight-GEMM multiplier be provisioned for the **widest**
bit-width the policy might assign (Lambda is fixed INT4). We synthesized `mate_pv` (N=8) on
GF180 (`gf180mcu_fd_sc_mcu7t5v0`, tt) at increasing weight width `VW`:

| VW | cell area (µm²) | vs W4 |
|---|---|---|
| 4 (Lambda) | 111,294 | — |
| 5 | 119,573 | +7.4% |
| 6 | 130,050 | +16.9% |
| 8 | 148,745 | **+33.7%** |

~35% of the MAC is fixed INT32 accumulators (VW-independent), so the *multiplier* portion
grows more steeply. **Also:** the weight-GEMM/FFN engine is **off-chip for the chipathon**,
so this cost would only ever land on the future N16 full chip. `n=1` synth (deterministic).

## Experiment 2 — does per-layer allocation beat uniform? (real Qwen2-1.5B weights)
Per-output-channel symmetric INT quant (the chip's `s=amax/qmax` contract) on all 28
layers' weight matrices; greedy water-filling allocation vs uniform at equal average bits.

- Per-layer W4 sensitivity is **nearly flat: spread 1.17× (max/min), CV 3.9%.**
- At avg 4 bits: uniform rel-err **0.1830** vs RAMP **0.1800** → **1.6% reduction**; the
  allocator upgrades **exactly one** of 28 layers (L17) 4→5b. ~0 bit-saving at equal error.
- Fixed-W4 silicon can't even use the upside (allocation wants *more* bits on hard layers;
  dropping to W3 is catastrophic — 41% err vs 18% at W4).

→ **Nothing to allocate on this model.** (Larger models may have more layer diversity, but
our target is 1.5B.) Proxy: weight-reconstruction error, not PPL.

## Experiment 3 — Scale Folding on Lambda's W4A8 (real activations)
Forward hooks on every `nn.Linear` over 6 calibration sentences: per-input-channel
activation abs-max → SmoothQuant scale `s_j = amax|X_j|^α / amax|W_j|^(1-α)`; compared W4A8
GEMM error (INT8 per-tensor activations × INT4 per-output-channel weights) with/without fold.

| config | α | baseline | folded | change |
|---|---|---|---|---|
| **W4A8 (Lambda)** | 0.3 | 0.181 | 0.167 | **−7.8%** |
| W4A8 | 0.5 | 0.181 | 0.183 | +1.3% |
| W4A8 | 0.7 | 0.181 | 0.241 | +33.7% |
| *control* W4**A4** | 0.5 | 0.619 | 0.392 | −36.6% |
| *control* W4**A12** | 0.5 | 0.165 | 0.181 | +10.0% |

The A4/A12 controls **validate the harness + mechanism**: folding helps big when activations
are the bottleneck (A4) and hurts when they're ~free (A12). Lambda's **A8** sits between —
a **real but modest ~8% win, only at tuned α=0.3** (α=0.5 is a wash, α=0.7 a disaster).

**Why it's free in silicon:** the per-channel activation scale folds into the preceding
**RMSNorm γ** (VecU already has per-channel RMSNorm weights) and the weight scale folds into
the weights — both offline. So it's a **compiler/weight-prep** step, no new hardware.
Caveats: per-GEMM reconstruction proxy (not PPL); α needs per-model tuning (AWQ grid-searches it).

### Experiment 3b — per-projection α grid-search (the AWQ trick)
Uniform α was modest and *mixed* (down_proj hurt). Grid-searching **α per projection type**
(`ramp_scalefold_perproj.py`, real Qwen2-1.5B, 8 calib seqs) makes it consistent and larger:

| proj | baseline | best α | folded | change |
|---|---|---|---|---|
| q_proj | 0.155 | 0.3 | 0.140 | −9.7% |
| k_proj | 0.131 | 0.2 | 0.117 | −10.6% |
| v_proj | 0.179 | 0.2 | 0.138 | **−22.9%** |
| o_proj | 0.203 | 0.5 | 0.193 | −5.1% |
| gate_proj | 0.127 | 0.3 | 0.124 | −2.8% |
| up_proj | 0.185 | 0.4 | 0.166 | −9.9% |
| down_proj | 0.228 | 0.3 | 0.233 | +2.1% |
| **ALL** | 0.173 | per-proj | 0.159 | **−8.1%** |
| ALL | 0.173 | 0.3 uniform | 0.162 | −6.0% |

Per-projection α gives **−8.1% aggregate** W4A8 GEMM error (vs −6.0% uniform), consistent across
projections (only down_proj — fed by the SwiGLU-gated activation — resists). `n=8` calib seqs;
GEMM-reconstruction proxy.

### Experiment 4 — the fold as a real pass, verified end-to-end on PPL
`scalefold_pass.py` implements Scale Folding as an offline weight-prep pass and proves it on real
Qwen2-1.5B. The **realizable** fold granularity (not the per-Linear idealization above): q/k/v share
`input_layernorm`, gate/up share `post_attention_layernorm`, so each group gets ONE shared scale s,
folded as `norm.γ /= s ; W[:,j] *= s[j]`. o_proj/down_proj aren't fed by a norm → left unfolded.
28 layers × 2 groups = **56 groups folded**, α=0.3.

|  | fp32 PPL | W4A8 PPL |
|---|---|---|
| baseline (no fold) | 10.8535 | 44.388 |
| **folded** | 10.8535 | **33.559** |

- **(a) Exactness — PASS:** folded fp32 PPL == baseline fp32 PPL to **Δ = 0.0000%**. The fold is
  mathematically lossless (absorbed into RMSNorm γ + weights), so it's safe to apply unconditionally.
- **(b) Benefit — W4A8 perplexity −24.4%** (44.39 → 33.56). The per-GEMM ~8% compounds across the
  network into a large PPL gain. **Zero silicon.**

Caveat that turned out to be load-bearing: this used **A8 per-tensor** fake-quant — the baseline
where SmoothQuant helps most. Lambda uses **per-token A8** (see Experiment 5), which flips the result.

### Experiment 5 — HARDENED against Lambda's real quant scheme (the result flips)
`scalefold_lambda_verify.py` re-runs the fold using Lambda's **actual** quant, via the repo's
fp16-exact codec `src/blocks/kve/analysis/channelquant_hw.py`: **per-token INT8** activations
(`q_per_token_hw`, dim=-1) for the GEMMs + the **ChannelQuant KV codec** (cq4+: per-channel grouped
G=128 INT4 keys + fp16 outliers, per-token INT4 values) in attention. Real Qwen2-1.5B:

| condition | PPL |
|---|---|
| fp reference (no quant) | 10.72 |
| ChannelQuant KV only (fp GEMM) | 11.31 (near-lossless, as advertised) |
| GEMM W4A8 **per-token**, no fold | 14.41 |
| GEMM W4A8 **per-token**, folded (α=0.3) | 14.97 → **−3.8% (fold HURTS)** |
| full Lambda (W4A8 + ChannelQuant KV), no fold | 16.92 |
| full Lambda, folded (α=0.3) | 16.81 → **+0.6% (noise)** |

α-sweep under Lambda's scheme (GEMM / full): α=0.1 **−15.9% / −17.8%**, α=0.2 −4.0% / −0.8%,
α=0.3 −3.8% / +0.6%, α=0.4 −3.7% / +0.5%. **No α is positive on the GEMM; best end-to-end is +0.6%
(noise).** Exactness re-confirmed (folded fp PPL == ref, Δ=0.0000%).

**Why it flips:** per-token INT8 already gives each token its own activation scale, so it absorbs the
per-channel activation outliers SmoothQuant migrates. With nothing left to migrate, folding only
pushes magnitude into the aggressive W4 weights and makes them *harder* to quantize. The −24% (Exp 4)
was purely an artifact of the weaker **per-tensor** A8 baseline. **Verdict: Scale Folding is DEAD for
Lambda.**

## Recommendation (compiler work)
1. **Do not** add variable weight precision to silicon (dead + off-chip anyway).
2. **Do NOT add Scale Folding** — hardened against Lambda's real per-token A8 + ChannelQuant it is
   neutral-to-negative at every α (Exp 5). Earlier "add it" recommendation **retracted**. The pass
   (`scalefold_pass.py`) stays as a documented, reproducible **negative result**.
3. **Redirect the RL-policy idea** to the axis where Lambda has diversity — per-tile / KV
   precision (`precision_controller`, KV tiers), i.e. the existing APA line, not weights.

**Meta-lesson:** a quant "win" must be measured against the *target's actual quant granularity*.
Per-tensor vs per-token A8 was the difference between "+24% free win" and "dead."

## Reproduce
```sh
# software (needs ccenv: numpy, torch-cpu, transformers, safetensors)
MDL=<hf snapshot of Qwen/Qwen2-1.5B (weights+config+tokenizer)>
ccenv/bin/python research/apa-precision-policy/analysis/ramp_perlayer_alloc.py --model-dir $MDL \
    --out research/apa-precision-policy/analysis/ramp_perlayer_qwen15b.json
ccenv/bin/python research/apa-precision-policy/analysis/ramp_scalefold_test.py --model-dir $MDL --alpha 0.3
ccenv/bin/python research/apa-precision-policy/analysis/scalefold_pass.py --model-dir $MDL --alpha 0.3   # Exp 4 (per-tensor baseline: -24%)
ccenv/bin/python research/apa-precision-policy/analysis/scalefold_lambda_verify.py --model-dir $MDL --alpha 0.3 --tier cq4+  # Exp 5 (Lambda scheme: dead)
ccenv/bin/python research/apa-precision-policy/analysis/make_ramp_figures.py

# silicon area sweep (needs docker + librelane 3.0.5 image + gf180 PDK)
#   yosys: read mate_pv.sv; chparam -set N 8 -set VW <4|5|6|8> mate_pv; synth -flatten;
#   dfflibmap+abc -liberty <gf180 tt lib>; stat -liberty  -> "Chip area for module"
```
