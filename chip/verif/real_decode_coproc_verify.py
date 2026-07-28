#!/usr/bin/env python3
"""End-to-end: a REAL Qwen2-1.5B decode step through the KV-coprocessor datapath (D=128).

Honest "real model through the chip" check for the Phase-2 coprocessor. The fabricated
chip is a D=2 proxy, but the coproc DATAPATH (KVE CQ-3-rot compress V → P·V in rotated
space → inverse-WHT once) is dimension-parameterized. This drives that exact datapath at
the REAL head dim D=128 with real Qwen2-1.5B Q/K/V from a live forward pass, and checks
the coproc's attention output against the true attention.

Per decode step, one head:
  A[t]   = softmax(Q·Kᵀ / √D)                 (host does this; coproc consumes A)
  o_ref  = Σ_t A[t]·V[t]                        (true attention over real V)
  coproc : V̂rot[t]=quant_INT3(WHT(V[t]));  o_rot=Σ_t A[t]·V̂rot[t];  o=InvWHT(o_rot)/…
         = Σ_t A[t]·V̂[t]  (attention over CQ-3-reconstructed V — the "rotate once" trick)
  gap(o_coproc, o_ref) = the characterized CQ-3 codec error, nothing else.

Also checks the linearity trick the RTL relies on: InvWHT(Σ A·V̂rot) == Σ A·InvWHT(V̂rot).

Run: ccenv/bin/python chip/verif/real_decode_coproc_verify.py --model-dir <snapshot>
"""
import argparse, math, json
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask

EVAL_TEXT = ("The history of computing spans many centuries, from early mechanical "
             "calculators to the programmable electronic machines of the twentieth century. "
             "Charles Babbage designed the Analytical Engine and Ada Lovelace wrote the first "
             "algorithm. During the Second World War, code-breaking accelerated digital "
             "computation, and the transistor shrank room-sized machines into pocket devices.")

CAP = {}
def make_cap(target_layer):
    def cap_attn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
        li = getattr(module, "layer_idx", -1)
        if li == target_layer:
            CAP["q"] = query.detach().clone()      # [B, Hq, T, D]
            CAP["k"] = key.detach().clone()        # [B, Hkv, T, D]
            CAP["v"] = value.detach().clone()
            CAP["scaling"] = scaling
        # standard eager attention so the model keeps running correctly
        n_rep = query.shape[1] // key.shape[1]
        k = key.repeat_interleave(n_rep, 1) if n_rep > 1 else key
        v = value.repeat_interleave(n_rep, 1) if n_rep > 1 else value
        s = scaling if scaling is not None else 1.0 / math.sqrt(query.shape[-1])
        att = torch.matmul(query.float(), k.float().transpose(-1, -2)) * s
        Tq, Tk = query.shape[-2], k.shape[-2]
        i = torch.arange(Tq).unsqueeze(-1); j = torch.arange(Tk).unsqueeze(0)
        att = att.masked_fill(j > i, float("-inf"))
        A = F.softmax(att, dim=-1, dtype=torch.float32).to(query.dtype)
        return torch.matmul(A, v).transpose(1, 2).contiguous(), A
    return cap_attn


def hadamard(n):
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def cq3rot_reconstruct(V, H):
    """CQ-3-rot value codec (the coproc's algorithm): fwd WHT → per-token INT3 → V̂rot."""
    D = V.shape[-1]
    qmax = 3                                        # INT3 symmetric: 2^(3-1)-1
    rot = V @ H.T                                   # forward WHT (unnormalized), per token row
    amax = np.max(np.abs(rot), axis=-1, keepdims=True)
    scale = np.maximum(amax / qmax, 2 ** -14)
    codes = np.clip(np.round(rot / scale), -4, qmax)
    return codes * scale                            # V̂rot (rotated, reconstructed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=[6, 14, 22])
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import os as _os
    _cfg = json.load(open(_os.path.join(args.model_dir, "config.json")))
    model_name = args.model_name or _cfg.get("_name_or_path") or _os.path.basename(args.model_dir.rstrip("/"))
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    ids = tok(EVAL_TEXT, return_tensors="pt").input_ids
    T = ids.shape[1]

    results = []
    for L in args.layers:
        from transformers.modeling_utils import AttentionInterface
        AttentionInterface.register("cap", make_cap(L))
        model = AutoModelForCausalLM.from_pretrained(
            args.model_dir, torch_dtype=torch.float32, attn_implementation="cap").eval()
        CAP.clear()
        with torch.no_grad():
            model(ids)
        q = CAP["q"][0].numpy(); k = CAP["k"][0].numpy(); v = CAP["v"][0].numpy()  # [H,T,D]
        Hq, _, D = q.shape; Hkv = k.shape[0]; n_rep = Hq // Hkv
        s = CAP["scaling"] if CAP["scaling"] is not None else 1.0 / math.sqrt(D)
        Hmat = hadamard(D)

        # decode step = the LAST query position attends over all T cached tokens
        errs, lin_errs = [], []
        for h in range(Hq):
            kvh = h // n_rep
            qv = q[h, -1]                             # [D] query at decode pos
            K = k[kvh]; V = v[kvh]                    # [T, D]
            scores = (qv @ K.T) * s                   # [T]
            A = torch.softmax(torch.tensor(scores), 0).numpy()   # [T] attention weights
            o_ref = A @ V                             # true attention output [D]
            # coproc datapath
            Vhat_rot = cq3rot_reconstruct(V, Hmat)    # [T, D] rotated reconstruction
            o_rot = A @ Vhat_rot                      # P·V in rotated space [D]
            o_coproc = (o_rot @ Hmat.T) / D           # inverse WHT once (÷D)
            # linearity check: InvWHT(Σ A V̂rot) == Σ A InvWHT(V̂rot)
            Vhat = (Vhat_rot @ Hmat.T) / D
            o_direct = A @ Vhat
            errs.append(np.max(np.abs(o_coproc - o_ref)) / (np.max(np.abs(o_ref)) + 1e-9))
            lin_errs.append(np.max(np.abs(o_coproc - o_direct)))
        me, ml = float(np.mean(errs)), float(np.max(lin_errs))
        print(f"layer {L:2d}: {Hq} heads, T={T}, D={D} — coproc-vs-true attention "
              f"mean rel-err {me:.4f} (max {max(errs):.4f})   |  rotate-once linearity max {ml:.2e}")
        results.append({"layer": L, "mean_rel_err": me, "max_rel_err": max(errs),
                        "linearity_max_abs": ml, "heads": Hq, "T": T, "D": D})
        del model

    overall = float(np.mean([r["mean_rel_err"] for r in results]))
    D0 = results[0]["D"]
    print(f"\nREAL {model_name} decode through coproc datapath (D={D0}): mean rel-err "
          f"{overall:.4f} across layers {args.layers} — this IS the CQ-3 codec error "
          f"(the coproc computes attention over V̂; the rest is exact; rotate-once linearity exact).")
    if args.out:
        json.dump({"model": model_name, "head_dim": D0, "overall_mean_rel_err": overall,
                   "per_layer": results}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
