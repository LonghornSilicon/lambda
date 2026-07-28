#!/usr/bin/env python3
"""Scale Folding with per-projection alpha grid-search (the AWQ trick).

The uniform-alpha result (ramp_scalefold_test.py) was ~8% at alpha=0.3 but MIXED per
projection (down_proj hurt). AWQ's actual method grid-searches the migration strength
per weight group. This picks the best alpha PER projection type on real Qwen2-1.5B and
reports the aggregate W4A8 GEMM-error reduction vs baseline (no fold) and vs uniform alpha.

Run: ccenv/bin/python .../ramp_scalefold_perproj.py --model-dir <snapshot>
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
    "Quantum computers exploit superposition and entanglement to process information.",
    "The ancient library at Alexandria held hundreds of thousands of scrolls.",
]
PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def qc(W, bits, dim):
    qmax = (1 << (bits - 1)) - 1
    s = W.abs().amax(dim=dim, keepdim=True).clamp_min(1e-8) / qmax
    return torch.clamp(torch.round(W / s), -qmax - 1, qmax) * s


def qt(X, bits):
    qmax = (1 << (bits - 1)) - 1
    s = X.abs().amax().clamp_min(1e-8) / qmax
    return torch.clamp(torch.round(X / s), -qmax - 1, qmax) * s


def rel(Y, Yq):
    return float((Y - Yq).norm() / (Y.norm() + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--wbits", type=int, default=4)
    ap.add_argument("--abits", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=torch.float32).eval()
    linears = {n: m for n, m in model.named_modules()
               if isinstance(m, nn.Linear) and "lm_head" not in n}

    act_max = {}
    def cal(name):
        def h(m, inp, out):
            if not inp or inp[0] is None or inp[0].numel() == 0:
                return
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).abs().amax(0)
            act_max[name] = x if name not in act_max else torch.maximum(act_max[name], x)
        return h
    hs = [m.register_forward_hook(cal(n)) for n, m in linears.items()]
    with torch.no_grad():
        for s in CALIB:
            model(**tok(s, return_tensors="pt"))
    for h in hs: h.remove()

    # per-linear: baseline err + folded err at each alpha
    base_err, fold_err = {}, {}          # fold_err[name] = {alpha: err}
    def ev(name, mod):
        W = mod.weight.detach()
        w_in = W.abs().amax(0).clamp_min(1e-8)
        amax = act_max.get(name)
        def h(m, inp, out):
            if amax is None or not inp or inp[0] is None or inp[0].numel() == 0 or name in base_err:
                return
            X = inp[0].detach().reshape(-1, inp[0].shape[-1])
            Y = X @ W.t()
            base_err[name] = rel(Y, qt(X, args.abits) @ qc(W, args.wbits, 1).t())
            d = {}
            for a in ALPHAS:
                s = (amax.pow(a) / w_in.pow(1 - a)).clamp_min(1e-8)
                d[a] = rel(Y, qt(X / s, args.abits) @ qc(W * s, args.wbits, 1).t())
            fold_err[name] = d
        return h
    hs = [m.register_forward_hook(ev(n, m)) for n, m in linears.items()]
    with torch.no_grad():
        for s in CALIB:
            model(**tok(s, return_tensors="pt"))
    for h in hs: h.remove()

    import statistics as st
    names = sorted(base_err)
    # aggregate per projection type; pick best alpha per type
    print(f"W{args.wbits}A{args.abits}  per-projection alpha grid {ALPHAS}\n")
    print(f"{'proj':<11}{'baseline':>9}{'best_a':>8}{'folded':>9}{'change':>9}")
    per_proj_best = {}
    tot_b, tot_fbest, tot_funi = [], [], []
    for pj in PROJ:
        ns = [n for n in names if n.endswith(pj)]
        if not ns:
            continue
        b = st.mean(base_err[n] for n in ns)
        # best single alpha for this projection type (mean over its layers)
        best_a, best_e = None, 1e9
        for a in ALPHAS:
            e = st.mean(fold_err[n][a] for n in ns)
            if e < best_e:
                best_e, best_a = e, a
        per_proj_best[pj] = best_a
        print(f"{pj:<11}{b:>9.4f}{best_a:>8.1f}{best_e:>9.4f}{100*(best_e-b)/b:>+8.1f}%")
        for n in ns:
            tot_b.append(base_err[n]); tot_fbest.append(fold_err[n][best_a])
            tot_funi.append(fold_err[n][0.3])
    mb, mfb, mfu = st.mean(tot_b), st.mean(tot_fbest), st.mean(tot_funi)
    print(f"\n{'ALL':<11}{mb:>9.4f}{'':>8}{mfb:>9.4f}{100*(mfb-mb)/mb:>+8.1f}%   (per-proj best-α)")
    print(f"{'ALL':<11}{mb:>9.4f}{'0.3':>8}{mfu:>9.4f}{100*(mfu-mb)/mb:>+8.1f}%   (uniform α=0.3)")
    print(f"\nper-projection best α: {per_proj_best}")
    print(f"Verdict: per-proj Scale Folding reduces W4A8 GEMM error by "
          f"{100*(1-mfb/mb):.1f}% (vs {100*(1-mfu/mb):.1f}% uniform) — zero silicon (folds into RMSNorm γ).")
    if args.out:
        json.dump({"per_proj_best_alpha": per_proj_best, "mean_base": mb,
                   "mean_fold_perproj": mfb, "mean_fold_uniform03": mfu,
                   "alphas": ALPHAS}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
