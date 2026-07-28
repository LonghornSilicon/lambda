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

## TL;DR verdict
| RAMP idea | On chip | On host / compiler | Verdict |
|---|---|---|---|
| **Per-layer weight bit allocation** | +34% MAC area (up to W8) | can't exploit on fixed-W4 chip | **DEAD** |
| **Scale Folding** | n/a (it's offline) | **−8% W4A8 GEMM err at tuned α, ZERO silicon** | **KEEP — host/compiler only** |
| RL-policy *methodology* | — | redirect to per-tile/KV axis (the APA line) | reuse elsewhere |

**Bottom line:** RAMP's headline (per-layer allocation) is not worth it for Lambda. Its
Scale Folding sub-trick is a cheap **compiler-side** win (~8% weight-path error reduction,
no hardware) and is worth adding to the weight-prep flow. Track this under compiler work.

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

Caveats: W4A8 fake-quant = W4 per-output-channel + A8 per-tensor (a simple baseline; per-tensor
activation quant is where SmoothQuant helps most — a per-token activation scheme would show less);
PPL on one ~300-token passage; fixed α=0.3 (per-group grid-search would refine). o_proj/down_proj
unfolded (a fuller SmoothQuant folds o←v). But exactness is proven and the direction is strong:
**Scale Folding is a real, free, drop-in weight-prep pass for Lambda's W4A8 flow.**

## Recommendation (compiler work)
1. **Do not** add variable weight precision to silicon (dead + off-chip anyway).
2. **Add Scale Folding to the host weight-prep / compiler flow** (fold into RMSNorm γ +
   weights, grid-search α ~0.2–0.4). Expected ~8% W4A8 error reduction, zero area. Validate
   on PPL before committing (this study is a GEMM-error proxy).
3. **Redirect the RL-policy idea** to the axis where Lambda has diversity — per-tile / KV
   precision (`precision_controller`, KV tiers), i.e. the existing APA line, not weights.

## Reproduce
```sh
# software (needs ccenv: numpy, torch-cpu, transformers, safetensors)
MDL=<hf snapshot of Qwen/Qwen2-1.5B (weights+config+tokenizer)>
ccenv/bin/python research/apa-precision-policy/analysis/ramp_perlayer_alloc.py --model-dir $MDL \
    --out research/apa-precision-policy/analysis/ramp_perlayer_qwen15b.json
ccenv/bin/python research/apa-precision-policy/analysis/ramp_scalefold_test.py --model-dir $MDL --alpha 0.3
ccenv/bin/python research/apa-precision-policy/analysis/make_ramp_figures.py

# silicon area sweep (needs docker + librelane 3.0.5 image + gf180 PDK)
#   yosys: read mate_pv.sv; chparam -set N 8 -set VW <4|5|6|8> mate_pv; synth -flatten;
#   dfflibmap+abc -liberty <gf180 tt lib>; stat -liberty  -> "Chip area for module"
```
