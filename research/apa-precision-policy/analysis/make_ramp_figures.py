#!/usr/bin/env python3
"""Regenerate the RAMP-feasibility figure from the logged data.

  ccenv/bin/python research/apa-precision-policy/analysis/make_ramp_figures.py

Reads ramp_feasibility_data.json (+ ramp_perlayer_qwen15b.json) and writes
figures/ramp_feasibility.png. Pure function of the logged measurements.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "ramp_feasibility_data.json")))
FIGDIR = os.path.join(HERE, "figures")
os.makedirs(FIGDIR, exist_ok=True)

# colorblind-safe
BLUE, GREEN, RED, GREY = "#3B6EA5", "#2E8B57", "#C0392B", "#7f7f7f"
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25})

fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.0))

# --- Panel A: silicon area vs weight width (RAMP cost) ---
sa = D["silicon_area_vs_weight_width"]["points"]
vw = [p["VW"] for p in sa]; area = [p["area"] / 1000 for p in sa]
base = area[0]
bars = ax[0].bar([str(v) for v in vw], area,
                 color=[BLUE if v == 4 else GREY for v in vw])
for v, a in zip(vw, area):
    ax[0].text(str(v), a + 1, f"+{100*(a-base)/base:.0f}%" if v != 4 else "W4\nbaseline",
               ha="center", va="bottom", fontsize=8)
ax[0].set_title("Silicon cost of RAMP variable weight width\n(mate_pv MAC, N=8, GF180 synth)")
ax[0].set_xlabel("weight bit-width (VW)"); ax[0].set_ylabel("cell area (10³ µm²)")
ax[0].set_ylim(0, max(area) * 1.18)

# --- Panel B: per-layer weight sensitivity (why allocation is dead) ---
pl = json.load(open(os.path.join(HERE, "ramp_perlayer_qwen15b.json")))
e = np.array(pl["per_layer_err"]); i4 = pl["bits_grid"].index(4)
err4 = e[:, i4]
ax[1].bar(range(len(err4)), err4, color=BLUE)
ax[1].axhline(err4.mean(), color=RED, ls="--", lw=1, label=f"mean {err4.mean():.3f}")
ax[1].set_title(f"Per-layer W4 weight sensitivity, Qwen2-1.5B\nspread only "
                f"{err4.max()/err4.min():.2f}× → nothing to allocate")
ax[1].set_xlabel("transformer layer"); ax[1].set_ylabel("rel. quant error (W4)")
ax[1].set_ylim(0, err4.max() * 1.25); ax[1].legend(loc="upper right", fontsize=8)

# --- Panel C: Scale Folding W4A8 sweep + controls ---
sw = D["scale_folding"]["sweep"]
labels = [f"W4A{s['abits']}\nα={s['alpha']}" for s in sw]
x = np.arange(len(sw)); w = 0.38
ax[2].bar(x - w/2, [s["base"] for s in sw], w, color=GREY, label="baseline")
foldcol = [GREEN if s["change_pct"] < -3 else RED if s["change_pct"] > 3 else "#B8A000"
           for s in sw]
ax[2].bar(x + w/2, [s["fold"] for s in sw], w, color=foldcol, label="Scale-Folded")
for i, s in enumerate(sw):
    ax[2].text(i + w/2, s["fold"] + 0.008, f"{s['change_pct']:+.0f}%",
               ha="center", va="bottom", fontsize=7.5)
ax[2].set_xticks(x); ax[2].set_xticklabels(labels, fontsize=7.5)
ax[2].set_title("Scale Folding: only helps when activations bottleneck\n"
                "Lambda=W4A8 (green α=0.3 = −8%); A4 control confirms mechanism")
ax[2].set_ylabel("mean GEMM rel. error"); ax[2].legend(loc="upper left", fontsize=8)
# mark Lambda's config
ax[2].annotate("Lambda\nconfig", xy=(1, 0.02), xytext=(1, 0.02),
               ha="center", fontsize=7, color=BLUE, fontweight="bold")

fig.suptitle("RAMP (arXiv 2603.17891) feasibility for Lambda — silicon cost vs software benefit",
             fontsize=11, y=1.02)
fig.tight_layout()
out = os.path.join(FIGDIR, "ramp_feasibility.png")
fig.savefig(out, dpi=130, bbox_inches="tight")
print("wrote", out)
