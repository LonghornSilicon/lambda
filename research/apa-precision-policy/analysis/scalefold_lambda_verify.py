#!/usr/bin/env python3
"""Harden Scale Folding against Lambda's REAL quant scheme (per-token A8 + ChannelQuant KV).

The first verification (scalefold_pass.py) used a generic W4/per-out-channel + A8/PER-TENSOR
fake-quant — and per-tensor activation quant is exactly where SmoothQuant helps MOST. Lambda
actually uses **per-token INT8** activations (kve `q_per_token_hw`, dim=-1) and a **ChannelQuant
KV codec** (per-channel grouped INT4 keys + per-token INT4 values, cq4+ with fp16 outliers). This
re-runs the fold under Lambda's scheme, using the repo's fp16-exact codec
(`src/blocks/kve/analysis/channelquant_hw.py`), to see whether the −24% survives.

Conditions (all on real Qwen2-1.5B, one eval passage):
  ref_fp        : no GEMM quant, fp attention                      (reference PPL)
  gemm_base/fold: W4 weights + PER-TOKEN A8 activations, fp attn   (isolates the fold on the GEMM)
  full_base/fold: + ChannelQuant cq4+ KV codec in attention        (Lambda's full scheme)
Fold exactness is also re-checked (folded fp == ref_fp).

Run: ccenv/bin/python .../scalefold_lambda_verify.py --model-dir <snapshot> --alpha 0.3
"""
import argparse, json, math, importlib.util, os, sys
import torch, torch.nn as nn
from contextlib import nullcontext
from transformers import AutoModelForCausalLM, AutoTokenizer

# import the repo's fp16-exact ChannelQuant codec (registers "kvce_hw" attention)
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
CQ_PATH = os.path.join(REPO, "src/blocks/kve/analysis/channelquant_hw.py")
spec = importlib.util.spec_from_file_location("channelquant_hw", CQ_PATH)
cq = importlib.util.module_from_spec(spec); sys.modules["channelquant_hw"] = cq
spec.loader.exec_module(cq)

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
    "quantization, and novel architectures to keep improving performance within budgets."
)


def qdq_w(W, bits=4):                      # per-output-channel INT4 (Lambda: s=amax/qmax)
    qmax = (1 << (bits - 1)) - 1
    s = W.abs().amax(1, keepdim=True).clamp_min(1e-8) / qmax
    return torch.clamp(torch.round(W / s), -qmax - 1, qmax) * s


class FakeQuantLambda:
    """W4 per-out-channel weights + PER-TOKEN A8 activations (kve q_per_token_hw)."""
    def __init__(self, model):
        self.model = model; self.saved = {}; self.hooks = []
    def __enter__(self):
        for n, m in self.model.named_modules():
            if isinstance(m, nn.Linear) and "lm_head" not in n:
                self.saved[n] = m.weight.data.clone()
                m.weight.data = qdq_w(m.weight.data, 4)
                self.hooks.append(m.register_forward_pre_hook(
                    lambda mod, inp: (cq.q_per_token_hw(inp[0].float(), 8).to(inp[0].dtype),) + inp[1:]))
        return self
    def __exit__(self, *a):
        for h in self.hooks: h.remove()
        for n, m in self.model.named_modules():
            if n in self.saved: m.weight.data = self.saved[n]


def ppl(model, ids, quant, attn_mode, tier="cq4+"):
    cq.CFG["mode"] = "hw" if attn_mode == "kv" else "fp16"
    cq.CFG["tier"] = tier
    ctx = FakeQuantLambda(model) if quant else nullcontext()
    with ctx, torch.no_grad():
        out = model(ids, labels=ids)
    return math.exp(out.loss.item())


def do_fold(model, tok, alpha):
    layers = model.model.layers
    GROUPS = [("input_layernorm", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
              ("post_attention_layernorm", ["mlp.gate_proj", "mlp.up_proj"])]
    act_max, hooks = {}, []
    def mk(li, nm):
        def h(mod, inp):
            if not inp or inp[0] is None or inp[0].numel() == 0: return
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).abs().amax(0)
            k = (li, nm); act_max[k] = x if k not in act_max else torch.maximum(act_max[k], x)
        return h
    for li, layer in enumerate(layers):
        hooks.append(layer.self_attn.q_proj.register_forward_pre_hook(mk(li, "input_layernorm")))
        hooks.append(layer.mlp.gate_proj.register_forward_pre_hook(mk(li, "post_attention_layernorm")))
    cq.CFG["mode"] = "fp16"
    with torch.no_grad():
        for s in CALIB: model(**tok(s, return_tensors="pt"))
    for h in hooks: h.remove()
    def get(layer, d):
        o = layer
        for p in d.split("."): o = getattr(o, p)
        return o
    ng = 0
    for li, layer in enumerate(layers):
        for nm, projs in GROUPS:
            k = (li, nm)
            if k not in act_max: continue
            ws = [get(layer, p).weight for p in projs]
            w_in = torch.stack([w.abs().amax(0) for w in ws]).amax(0).clamp_min(1e-8)
            s = (act_max[k].clamp_min(1e-8).pow(alpha) / w_in.pow(1 - alpha)).clamp_min(1e-5)
            get(layer, nm).weight.data /= s
            for p in projs: get(layer, p).weight.data *= s.unsqueeze(0)
            ng += 1
    return ng


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--alpha", type=float, default=0.3)
    ap.add_argument("--tier", default="cq4+")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, torch_dtype=torch.float32, attn_implementation="kvce_hw").eval()
    ids = tok(EVAL_TEXT, return_tensors="pt").input_ids

    R = {}
    R["ref_fp"] = ppl(model, ids, quant=False, attn_mode="fp")
    R["kv_only"] = ppl(model, ids, quant=False, attn_mode="kv", tier=args.tier)  # ChannelQuant alone
    R["gemm_base"] = ppl(model, ids, quant=True, attn_mode="fp")
    R["full_base"] = ppl(model, ids, quant=True, attn_mode="kv", tier=args.tier)

    ng = do_fold(model, tok, args.alpha)

    R["fold_fp"] = ppl(model, ids, quant=False, attn_mode="fp")     # exactness re-check
    R["gemm_fold"] = ppl(model, ids, quant=True, attn_mode="fp")
    R["full_fold"] = ppl(model, ids, quant=True, attn_mode="kv", tier=args.tier)

    print(f"Qwen2-1.5B — Scale Folding under LAMBDA's scheme  α={args.alpha}  KV={args.tier}  "
          f"({ng} groups folded)\n")
    print(f"{'condition':<40}{'PPL':>10}")
    print(f"{'fp reference (no quant)':<40}{R['ref_fp']:>10.4f}")
    print(f"{'ChannelQuant KV only (fp GEMM)':<40}{R['kv_only']:>10.4f}")
    print(f"{'--- GEMM W4A8 (per-token), fp attn ---':<40}")
    print(f"{'  baseline':<40}{R['gemm_base']:>10.4f}")
    print(f"{'  folded':<40}{R['gemm_fold']:>10.4f}   ({100*(1-R['gemm_fold']/R['gemm_base']):+.1f}%)")
    print(f"{'--- FULL Lambda: W4A8 + ChannelQuant KV ---':<40}")
    print(f"{'  baseline':<40}{R['full_base']:>10.4f}")
    print(f"{'  folded':<40}{R['full_fold']:>10.4f}   ({100*(1-R['full_fold']/R['full_base']):+.1f}%)")
    eq = abs(R['fold_fp'] - R['ref_fp']) / R['ref_fp']
    print(f"\nexactness: folded fp PPL {R['fold_fp']:.4f} vs ref {R['ref_fp']:.4f}  Δ={100*eq:.4f}%  "
          f"({'PASS' if eq < 1e-3 else 'FAIL'})")
    print(f"HARDENED VERDICT: under per-token A8 the fold gives "
          f"{100*(1-R['gemm_fold']/R['gemm_base']):+.1f}% on the GEMM; "
          f"end-to-end with ChannelQuant KV: {100*(1-R['full_fold']/R['full_base']):+.1f}%.")
    if args.out:
        R["alpha"] = args.alpha; R["tier"] = args.tier; R["groups"] = ng
        json.dump(R, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
