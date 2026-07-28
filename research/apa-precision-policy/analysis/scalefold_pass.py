#!/usr/bin/env python3
"""Scale Folding weight-prep pass + END-TO-END verification (real Qwen2-1.5B).

Implements the AWQ/SmoothQuant fold as an offline compiler pass and PROVES it:
  (a) it is mathematically exact — the folded fp32 model's perplexity equals the
      original's (the fold is absorbed into RMSNorm γ + weights, no accuracy change);
  (b) it improves the W4A8 quantized perplexity (the actual benefit).

Fold granularity respects Qwen2's structure (this is the real constraint, not the
per-Linear idealization in ramp_scalefold_perproj.py):
  - {q,k,v}_proj share `input_layernorm` → ONE shared per-channel scale s, folded as
        input_layernorm.weight /= s ;  q/k/v.weight[:, j] *= s[j]
  - {gate,up}_proj share `post_attention_layernorm` → one shared s, same fold.
  - o_proj (fed by attention out) and down_proj (fed by SwiGLU) are NOT fed by a
    norm → cannot be folded losslessly → left unfolded (honest limitation).

Exactness: for z = W·(γ ⊙ x_norm), setting γ'=γ/s and W'[:,j]=W[:,j]·s[j] gives
z' = Σ_j W[:,j]·s_j·(γ_j/s_j)·x_norm_j = z. Bit-level up to fp rounding.

Run: ccenv/bin/python .../scalefold_pass.py --model-dir <snapshot> --alpha 0.3
"""
import argparse, json, math
import torch, torch.nn as nn
from contextlib import nullcontext
from transformers import AutoModelForCausalLM, AutoTokenizer

CALIB = [
    "The quick brown fox jumps over the lazy dog near the riverbank at dawn.",
    "In 1969, the Apollo 11 mission landed the first humans on the Moon.",
    "Transformer language models compute attention over a cache of past tokens.",
    "Photosynthesis converts carbon dioxide and water into glucose and oxygen.",
    "The stock market fell sharply before recovering on strong earnings reports.",
    "She carefully measured each ingredient before folding the batter together.",
    "Quantum computers exploit superposition and entanglement to process information.",
    "The ancient library at Alexandria held hundreds of thousands of scrolls.",
]
EVAL_TEXT = (
    "The history of computing spans many centuries, from early mechanical calculators "
    "to the programmable electronic machines of the twentieth century. Charles Babbage "
    "designed the Analytical Engine, a mechanical general-purpose computer, and Ada "
    "Lovelace wrote what is often considered the first algorithm intended for such a "
    "machine. During the Second World War, code-breaking efforts accelerated the "
    "development of digital computation, and the ENIAC demonstrated large-scale "
    "electronic calculation. The invention of the transistor and later the integrated "
    "circuit shrank machines that once filled rooms into devices that fit in a pocket. "
    "Software evolved in parallel: assembly languages gave way to high-level languages "
    "such as Fortran, C, and Python, each raising the level of abstraction available to "
    "programmers. The rise of the internet connected these machines into a global "
    "network, enabling instant communication, electronic commerce, and vast searchable "
    "archives of human knowledge. More recently, machine learning and large neural "
    "networks have transformed how computers process language, images, and speech, "
    "shifting many tasks from explicit programming to learned statistical models. As "
    "hardware approaches physical limits, researchers explore specialized accelerators, "
    "quantization, and novel architectures to keep improving performance and efficiency "
    "within tight power budgets, ensuring that computation continues to advance."
)


def qdq_w(W, bits):                       # per-output-channel symmetric
    qmax = (1 << (bits - 1)) - 1
    s = W.abs().amax(1, keepdim=True).clamp_min(1e-8) / qmax
    return torch.clamp(torch.round(W / s), -qmax - 1, qmax) * s


def qdq_a(x, bits):                        # per-tensor symmetric
    qmax = (1 << (bits - 1)) - 1
    s = x.abs().amax().clamp_min(1e-8) / qmax
    return torch.clamp(torch.round(x / s), -qmax - 1, qmax) * s


class FakeQuant:
    """W4 (per-out-channel) weights + A8 (per-tensor) activations on all block Linears."""
    def __init__(self, model, wbits=4, abits=8):
        self.model, self.wbits, self.abits = model, wbits, abits
        self.saved, self.hooks = {}, []
    def __enter__(self):
        for n, m in self.model.named_modules():
            if isinstance(m, nn.Linear) and "lm_head" not in n:
                self.saved[n] = m.weight.data.clone()
                m.weight.data = qdq_w(m.weight.data, self.wbits)
                ab = self.abits
                self.hooks.append(m.register_forward_pre_hook(
                    lambda mod, inp, ab=ab: (qdq_a(inp[0], ab),) + inp[1:]))
        return self
    def __exit__(self, *a):
        for h in self.hooks:
            h.remove()
        for n, m in self.model.named_modules():
            if n in self.saved:
                m.weight.data = self.saved[n]


def ppl(model, ids, quant=False):
    ctx = FakeQuant(model) if quant else nullcontext()
    with ctx, torch.no_grad():
        out = model(ids, labels=ids)
    return math.exp(out.loss.item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    a = args.alpha

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=torch.float32).eval()
    layers = model.model.layers

    # ---- calibrate per-group input-activation abs-max (per input channel) ----
    GROUPS = [("input_layernorm", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
              ("post_attention_layernorm", ["mlp.gate_proj", "mlp.up_proj"])]
    act_max = {}   # (layer_idx, norm_name) -> tensor[hidden]
    hooks = []
    def mk(li, nm):
        def h(mod, inp):
            if not inp or inp[0] is None or inp[0].numel() == 0:
                return
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).abs().amax(0)
            k = (li, nm)
            act_max[k] = x if k not in act_max else torch.maximum(act_max[k], x)
        return h
    for li, layer in enumerate(layers):
        # first proj of each group sees the group's input activation
        hooks.append(layer.self_attn.q_proj.register_forward_pre_hook(mk(li, "input_layernorm")))
        hooks.append(layer.mlp.gate_proj.register_forward_pre_hook(mk(li, "post_attention_layernorm")))
    with torch.no_grad():
        for s in CALIB:
            model(**tok(s, return_tensors="pt"))
    for h in hooks:
        h.remove()

    eval_ids = tok(EVAL_TEXT, return_tensors="pt").input_ids

    # ---- baselines (before fold) ----
    base_fp = ppl(model, eval_ids, quant=False)
    base_q = ppl(model, eval_ids, quant=True)

    # ---- apply the fold ----
    def get(layer, dotted):
        o = layer
        for p in dotted.split("."):
            o = getattr(o, p)
        return o
    folded_layers = 0
    for li, layer in enumerate(layers):
        for nm, projs in GROUPS:
            k = (li, nm)
            if k not in act_max:
                continue
            ws = [get(layer, p).weight for p in projs]
            w_in = torch.stack([w.abs().amax(0) for w in ws]).amax(0).clamp_min(1e-8)  # per input ch
            amax = act_max[k].clamp_min(1e-8)
            s = (amax.pow(a) / w_in.pow(1 - a)).clamp_min(1e-5)          # shared scale
            get(layer, nm).weight.data /= s                              # fold into RMSNorm γ
            for p in projs:
                get(layer, p).weight.data *= s.unsqueeze(0)              # fold into weight columns
            folded_layers += 1

    # ---- after fold ----
    fold_fp = ppl(model, eval_ids, quant=False)
    fold_q = ppl(model, eval_ids, quant=True)

    print(f"Qwen2-1.5B Scale Folding pass  α={a}  ({folded_layers} groups folded: q/k/v + gate/up)\n")
    print(f"{'':<22}{'fp32 PPL':>12}{'W4A8 PPL':>12}")
    print(f"{'baseline (no fold)':<22}{base_fp:>12.4f}{base_q:>12.4f}")
    print(f"{'folded':<22}{fold_fp:>12.4f}{fold_q:>12.4f}")
    print()
    eq = abs(fold_fp - base_fp) / base_fp
    print(f"(a) EXACTNESS: folded fp32 PPL vs baseline fp32 PPL  Δ = {100*eq:.4f}%  "
          f"→ {'PASS (fold is lossless)' if eq < 1e-3 else 'FAIL — fold not equivalence-preserving'}")
    imp = 100 * (1 - fold_q / base_q)
    print(f"(b) BENEFIT:   W4A8 PPL  {base_q:.4f} → {fold_q:.4f}  = {imp:+.1f}%  "
          f"({'improves' if imp > 0 else 'worse'})")

    if args.out:
        json.dump({"alpha": a, "groups_folded": folded_layers,
                   "base_fp_ppl": base_fp, "base_w4a8_ppl": base_q,
                   "fold_fp_ppl": fold_fp, "fold_w4a8_ppl": fold_q,
                   "exactness_rel_delta": eq, "w4a8_ppl_improvement_pct": imp},
                  open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
