#!/usr/bin/env python3
"""RAMP feasibility — per-layer weight bit-allocation on real Qwen2-1.5B.

Tests RAMP's core claim (arXiv 2603.17891): does allocating weight bit-widths
*per layer* by sensitivity beat *uniform* quantization at the SAME average bits?

Method (no model inference needed — pure weight reconstruction):
  * Load every transformer layer's weight matrices from the real Qwen2-1.5B
    safetensors (bf16 -> fp32).
  * Quantize each with the chip's scheme (per-output-channel symmetric INT, the
    same `s = amax/qmax` contract as the KVE/MatE reference) at b in {3,4,5,6,8}.
  * Per-layer sensitivity = param-weighted relative Frobenius error err_l(b).
  * Compare two allocations at an equal average-bit budget B:
      - UNIFORM   : every layer at B bits.
      - RAMP-style: greedy marginal-gain allocation (water-filling) — spend the
        bit budget where it cuts total weighted error most.
  * Report total weighted error vs budget for both (the Pareto), and the
    effective-bit saving RAMP buys at equal error.

Run:  ccenv/bin/python research/apa-precision-policy/analysis/ramp_perlayer_alloc.py \
        --model-dir <hf snapshot dir> --out <json>
"""
import argparse, json, struct, glob, os
import numpy as np


def load_safetensors_fp32(path):
    """Minimal safetensors reader -> {name: fp32 ndarray}. Handles BF16/F16/F32."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        data = memoryview(f.read())
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        s, e = v["data_offsets"]
        raw = data[s:e]
        dt = v["dtype"]
        if dt == "BF16":
            u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
            arr = (u << 16).view(np.float32)
        elif dt == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        elif dt == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).copy()
        else:
            continue
        out[k] = arr.reshape(v["shape"])
    return out


def quant_dequant_perchannel(W, bits):
    """Per-output-channel symmetric INT round-trip (chip contract: s=amax/qmax)."""
    qmax = (1 << (bits - 1)) - 1                       # e.g. 7 (INT4), 127 (INT8)
    amax = np.max(np.abs(W), axis=1, keepdims=True)
    scale = np.maximum(amax / qmax, 1e-8)
    Wq = np.clip(np.round(W / scale), -qmax - 1, qmax) * scale
    return Wq.astype(np.float32)


def rel_fro_err(W, Wq):
    d = np.linalg.norm((W - Wq).ravel())
    n = np.linalg.norm(W.ravel()) + 1e-12
    return float(d / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bits", type=int, nargs="+", default=[3, 4, 5, 6, 8])
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.model_dir, "config.json")))
    n_layers = cfg["num_hidden_layers"]
    proj = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
            "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]

    # gather all weights across shards
    W = {}
    for st in sorted(glob.glob(os.path.join(args.model_dir, "*.safetensors"))):
        W.update(load_safetensors_fp32(st))

    BITS = args.bits
    # per-layer, per-bit weighted error (weight = param count)
    layer_err = np.zeros((n_layers, len(BITS)))          # relative Fro err
    layer_params = np.zeros(n_layers)
    for l in range(n_layers):
        tot_p, acc = 0, {b: 0.0 for b in BITS}
        for pj in proj:
            key = f"model.layers.{l}.{pj}.weight"
            if key not in W:
                continue
            M = W[key]
            p = M.size
            tot_p += p
            for bi, b in enumerate(BITS):
                acc[b] += (rel_fro_err(M, quant_dequant_perchannel(M, b)) ** 2) * p  # power-weighted
        layer_params[l] = tot_p
        for bi, b in enumerate(BITS):
            layer_err[l, bi] = np.sqrt(acc[b] / max(tot_p, 1))   # RMS rel err for the layer

    wparam = layer_params / layer_params.sum()

    def total_err(bit_idx_per_layer):
        # param-weighted RMS relative error across the model
        e2 = sum(wparam[l] * layer_err[l, bit_idx_per_layer[l]] ** 2 for l in range(n_layers))
        return float(np.sqrt(e2))

    def avg_bits(bit_idx_per_layer):
        return float(sum(wparam[l] * BITS[bit_idx_per_layer[l]] for l in range(n_layers)))

    # UNIFORM curve: all layers at bit b
    uniform = []
    for bi, b in enumerate(BITS):
        idx = [bi] * n_layers
        uniform.append({"avg_bits": avg_bits(idx), "err": total_err(idx), "bits": b})

    # RAMP-style greedy water-filling: start all at min bits, repeatedly upgrade
    # the layer whose next-bit upgrade gives the largest weighted-error drop per
    # extra average-bit, until we hit each target average budget.
    def ramp_alloc(target_avg):
        idx = [0] * n_layers                              # all at BITS[0] (min)
        while avg_bits(idx) < target_avg:
            best, bl = -1, None
            for l in range(n_layers):
                if idx[l] + 1 >= len(BITS):
                    continue
                de = (layer_err[l, idx[l]] ** 2 - layer_err[l, idx[l] + 1] ** 2) * wparam[l]
                db = (BITS[idx[l] + 1] - BITS[idx[l]]) * wparam[l]
                gain = de / db
                if gain > best:
                    best, bl = gain, l
            if bl is None:
                break
            idx[bl] += 1
        return idx

    ramp = []
    for b in BITS:
        idx = ramp_alloc(float(b))
        ramp.append({"avg_bits": avg_bits(idx), "err": total_err(idx), "target": b,
                     "bit_map": [BITS[i] for i in idx]})

    result = {
        "model": cfg.get("_name_or_path", "Qwen2-1.5B"),
        "n_layers": n_layers, "bits_grid": BITS,
        "per_layer_err": layer_err.tolist(),
        "per_layer_param_frac": wparam.tolist(),
        "uniform_curve": uniform,
        "ramp_curve": ramp,
    }
    json.dump(result, open(args.out, "w"), indent=2)

    # console summary
    print(f"Qwen2-1.5B  {n_layers} layers  bits={BITS}")
    print("\nUNIFORM (all layers same bits):")
    for u in uniform:
        print(f"  {u['bits']}b  avg={u['avg_bits']:.2f}  rel_err={u['err']:.4e}")
    print("\nRAMP per-layer allocation (equal avg-bit budget):")
    for r in ramp:
        print(f"  budget~{r['target']}b  avg={r['avg_bits']:.2f}  rel_err={r['err']:.4e}")
    # headline: RAMP error at ~4b vs uniform 4b, and bit-saving at equal err
    u4 = next(u for u in uniform if u["bits"] == 4)
    r4 = next(r for r in ramp if r["target"] == 4)
    print(f"\nAt avg~4 bits:  uniform={u4['err']:.4e}  RAMP={r4['err']:.4e}  "
          f"error reduction = {100*(1-r4['err']/u4['err']):.1f}%")


if __name__ == "__main__":
    main()
