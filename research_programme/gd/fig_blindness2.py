"""Redraw fig_blindness so the panel shows the DIVERGENCE, not a flat zero line.

The old left panel plotted frac_single vs slit width, which is 0 at every width and
therefore carries no information. The paper's claim is that topology collapse and metric
loss are separated by orders of magnitude, so that is what must be plotted.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / "figs"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "figure.dpi": 130, "savefig.bbox": "tight", "axes.grid": True,
    "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "font.family": "DejaVu Sans",
})

d = json.loads((ROOT / "data" / "blindness.json").read_text())
s = d["slit"]
w = [r["width"] for r in s]
fs = [r["frac_single"] for r in s]
acc = [r["voxel_accuracy"] for r in s]
iou = [r["iou_vs_clean"] for r in s]

eps = 1e-7
drop_topo = [max(1.0 - x, eps) for x in fs]
drop_acc = [max(1.0 - x, eps) for x in acc]
drop_iou = [max(1.0 - x, eps) for x in iou]

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))

ax[0].semilogy(w, drop_topo, "o-", color="#d62728", ms=4.5, lw=1.7,
               label="$1-\\mathrm{frac.\\ single}$")
ax[0].semilogy(w, drop_iou, "s-", color="#2ca02c", ms=3.5, lw=1.3, label="IoU drop")
ax[0].semilogy(w, drop_acc, "^-", color="#1f77b4", ms=3.5, lw=1.3, label="accuracy drop")
ax[0].set_xlabel("slit width (voxels)")
ax[0].set_ylabel("loss registered (log scale)")
ax[0].set_title("(a) Topology fails; metrics barely register")
ax[0].set_ylim(1e-5, 5)
ax[0].legend(frameon=False, loc="lower right")
ax[0].annotate(r"$4.2\times10^{-4}$", xy=(1, drop_acc[0]), xytext=(1.5, 2.5e-5),
               fontsize=7, color="#1f77b4",
               arrowprops=dict(arrowstyle="->", lw=0.7, color="#1f77b4"))
ax[0].annotate("complete\nfailure", xy=(1, 1.0), xytext=(2.2, 0.12),
               fontsize=7, color="#d62728",
               arrowprops=dict(arrowstyle="->", lw=0.7, color="#d62728"))

ax[1].plot(w, fs, "o-", color="#d62728", ms=3.5, lw=1.4, label="frac. single component")
ax[1].plot(w, acc, "^-", color="#1f77b4", ms=3.5, lw=1.4, label="per-voxel accuracy")
ax[1].plot(w, iou, "s-", color="#2ca02c", ms=3.5, lw=1.4, label="IoU vs clean")
ax[1].axhline(1.0, color="0.5", ls="--", lw=0.7)
ax[1].set_xlabel("slit width (voxels)")
ax[1].set_ylabel("metric value")
ax[1].set_ylim(-0.05, 1.08)
ax[1].set_title("(b) The same data as raw values")
ax[1].legend(frameon=False, loc="center left")

for ext in ("pdf", "png"):
    fig.savefig(FIGS / f"fig_blindness.{ext}")
print("wrote", FIGS / "fig_blindness.pdf")
print("width-1 drops: topo=%.3f iou=%.5f acc=%.6f" % (drop_topo[0], 1 - iou[0], 1 - acc[0]))
plt.close(fig)