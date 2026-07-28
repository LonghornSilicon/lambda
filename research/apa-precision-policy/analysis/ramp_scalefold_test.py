#!/usr/bin/env python3
"""RAMP Scale Folding feasibility on Lambda's W4A8 config (real Qwen2-1.5B).

RAMP's second idea (Scale Folding, SmoothQuant/AWQ family, arXiv 2603.17891) is
orthogonal to per-layer allocation: migrate per-input-channel activation outliers
into the weights so the ACTIVATION quantization gets easier —
    Y = (X · diag(s)^-1) · (diag(s) · W^T),   s_j = amax|X_j|^a / amax|W_j|^(1-a)
X'=X/s is quant-friendly; W'=W·s absorbs it; Y is unchanged in fp32.

Question for Lambda: does folding reduce the **W4A8 GEMM error** (INT8 activations
× INT4 per-output-channel weights) vs no folding? SmoothQuant helps most when
ACTIVATIONS are the bottleneck (low-bit / per-tensor). Lambda's activations are
INT8 (generous), weights INT4 (aggressive) — so a priori the weights are the
limiter and folding may not help. This measures it on real activations.

Two calibration passes over a few sentences with forward hooks on every Linear:
  pass 1 -> per-input-channel activation abs-max (act_scale)
  pass 2 -> per-linear relative GEMM error, baseline vs folded.

Run: ccenv/bin/python .../ramp_scalefold_test.py --model-dir <snapshot> --alpha 0.5
"""
import argparse, os, json
import torch, torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

CALIB = [
    "The quick brown fox jumps over the lazy dog near the riverbank at dawn.",
    "In 1969, the Apollo 11 mission landed the first humans on the Moon.",
    "Transformer language models compute attention over a cache of past tokens.",
    "Photosynthesis converts carbon dioxide and water into glucose and oxygen.",
    "The stock market fell sharply before recovering on strong earnings reports.",
    "She carefully measured each ingredient before folding the batter together.",
]


def q_int_perchannel(W, bits, dim):
    qmax = (1 << (bits - 1)) - 1
    amax = W.abs().amax(dim=dim, keepdim=True).clamp_min(1e-8)
    s = amax / qmax
    return torch.clamp(torch.round(W / s), -qmax - 1, qmax) * s


def q_int_pertensor(X, bits):
    qmax = (1 << (bits - 1)) - 1
    s = X.abs().amax().clamp_min(1e-8) / qmax
    return torch.clamp(torch.round(X / s), -qmax - 1, qmax) * s


def rel_err(Y, Yq):
    return (Y - Yq).norm() / (Y.norm() + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--wbits", type=int, default=4)
    ap.add_argument("--abits", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=torch.float32)
    model.eval()

    linears = {n: m for n, m in model.named_modules()
               if isinstance(m, nn.Linear) and "lm_head" not in n}

    # ---- pass 1: per-input-channel activation abs-max ----
    act_max = {}

    def mk_cal(name):
        def hook(mod, inp, out):
            if not inp or inp[0] is None:
                return
            t = inp[0].detach()
            if t.numel() == 0:
                return
            x = t.reshape(-1, t.shape[-1]).abs().amax(0)
            act_max[name] = x if name not in act_max else torch.maximum(act_max[name], x)
        return hook

    hs = [m.register_forward_hook(mk_cal(n)) for n, m in linears.items()]
    with torch.no_grad():
        for s in CALIB:
            model(**tok(s, return_tensors="pt"))
    for h in hs:
        h.remove()

    # ---- pass 2: per-linear W4A8 error, baseline vs folded ----
    err_base, err_fold = {}, {}
    a = args.alpha

    def mk_eval(name, mod):
        W = mod.weight.detach()                       # [out, in]
        w_absmax_in = W.abs().amax(dim=0).clamp_min(1e-8)   # per input channel
        amax = act_max[name].clamp_min(1e-8)               # per input channel
        s = (amax.pow(a) / w_absmax_in.pow(1 - a)).clamp_min(1e-8)   # SmoothQuant scale

        def hook(m, inp, out):
            if not inp or inp[0] is None or inp[0].numel() == 0:
                return
            X = inp[0].detach().reshape(-1, inp[0].shape[-1])   # [tok, in]
            if name not in act_max:
                return
            Y = X @ W.t()                                       # fp32 reference (no bias)
            # baseline W4A8
            Yb = q_int_pertensor(X, args.abits) @ q_int_perchannel(W, args.wbits, 1).t()
            # folded: X'=X/s, W'=W*s (per input channel)
            Xs = X / s
            Ws = W * s
            Yf = q_int_pertensor(Xs, args.abits) @ q_int_perchannel(Ws, args.wbits, 1).t()
            eb, ef = float(rel_err(Y, Yb)), float(rel_err(Y, Yf))
            err_base[name] = eb if name not in err_base else max(err_base[name], eb)
            err_fold[name] = ef if name not in err_fold else max(err_fold[name], ef)
        return hook

    hs = [m.register_forward_hook(mk_eval(n, m)) for n, m in linears.items()]
    with torch.no_grad():
        for s in CALIB:
            model(**tok(s, return_tensors="pt"))
    for h in hs:
        h.remove()

    names = sorted(err_base)
    import statistics as st
    mb = st.mean(err_base[n] for n in names)
    mf = st.mean(err_fold[n] for n in names)
    # by projection type
    kinds = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    print(f"W{args.wbits}A{args.abits}  SmoothQuant alpha={a}  ({len(names)} linears, {len(CALIB)} calib seqs)\n")
    print(f"{'projection':<12} {'base_err':>10} {'fold_err':>10} {'change':>9}")
    for k in kinds:
        bs = [err_base[n] for n in names if n.endswith(k)]
        fs = [err_fold[n] for n in names if n.endswith(k)]
        if bs:
            b, f = st.mean(bs), st.mean(fs)
            print(f"{k:<12} {b:>10.4f} {f:>10.4f} {100*(f-b)/b:>+8.1f}%")
    print(f"\n{'ALL':<12} {mb:>10.4f} {mf:>10.4f} {100*(mf-mb)/mb:>+8.1f}%")
    verdict = ("FOLD HELPS" if mf < mb * 0.97 else
               "NO MEANINGFUL BENEFIT" if mf < mb * 1.03 else "FOLD HURTS")
    print(f"\nVerdict (W4A8, Qwen2-1.5B): {verdict}  "
          f"(baseline {mb:.4f} -> folded {mf:.4f}, {100*(mf-mb)/mb:+.1f}%)")

    if args.out:
        json.dump({"wbits": args.wbits, "abits": args.abits, "alpha": a,
                   "mean_base": mb, "mean_fold": mf,
                   "per_linear_base": err_base, "per_linear_fold": err_fold},
                  open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
