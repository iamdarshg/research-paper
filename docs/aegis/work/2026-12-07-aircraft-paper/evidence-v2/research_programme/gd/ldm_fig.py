"""Figure for the spatial-latent LDM: does it produce aircraft, and does it respond
to the requested regime?

Two panels:
  A) PLAN / PROFILE montage: real held-out airframes (brown) beside generated samples
     for each regime (blue), so the reader can judge "is this an aircraft" directly.
  B) Structural bar chart: quantified lobes / hull-fill per population against the
     real corpus, with the previous pipeline's unconditional arm for reference.

Reads `data/ldm_samples.npz` and `data/ldm_eval.json`.
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
FIGS = os.path.join(PROG, "figs")

REGIMES = ("endurance_hover", "dash", "long_range_cruise")
PRETTY = {"endurance_hover": "endurance\nhover", "dash": "dash",
          "long_range_cruise": "long range\ncruise"}


def plan(v):
    return np.asarray(v, bool).max(axis=0)


def profile(v):
    return np.asarray(v, bool).max(axis=1)


def main() -> int:
    z = np.load(os.path.join(DATA, "ldm_samples.npz"))
    keys = [k for k in z.files if k.count("/") == 1 and "/" in k]
    if not keys:
        print("no sample stacks")
        return 2
    weights = sorted({k.split("/")[0] for k in keys})
    w = weights[-1] if len(weights) > 1 else weights[0]

    import gd.ldm as L
    X = L.load_volumes()
    tr, va = L.load_split()
    real = np.asarray(X[np.sort(va)], dtype=np.uint8)

    ns = 6
    cols = 1 + len(REGIMES)
    fig, axes = plt.subplots(2 * ns, cols, figsize=(2.35 * cols, 2.3 * 2 * ns),
                            gridspec_kw={"hspace": 0.05, "wspace": 0.08})
    rs = np.random.default_rng(0).choice(len(real), ns, replace=False)
    picks = {}
    for r in REGIMES:
        v = np.asarray(z[f"{w}/{r}"])
        picks[r] = np.random.default_rng(hash(r) % 9973).choice(len(v), ns, replace=False)

    for j in range(ns):
        row_plan, row_prof = 2 * j, 2 * j + 1
        for c in range(cols):
            for rr, fn in ((row_plan, plan), (row_prof, profile)):
                ax = axes[rr, c]
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_linewidth(0.4)
        # real
        rv = real[rs[j]]
        axes[row_plan, 0].imshow(plan(rv), cmap="copper", vmin=0, vmax=1)
        axes[row_prof, 0].imshow(profile(rv), cmap="copper", vmin=0, vmax=1)
        # generated
        for c, r in enumerate(REGIMES, start=1):
            gv = np.asarray(z[f"{w}/{r}"])[picks[r][j]]
            axes[row_plan, c].imshow(plan(gv), cmap="Blues", vmin=0, vmax=1)
            axes[row_prof, c].imshow(profile(gv), cmap="Blues", vmin=0, vmax=1)

    axes[0, 0].set_title("real held-out\nairframes", fontsize=10, color="#8a4b08")
    for c, r in enumerate(REGIMES, start=1):
        axes[0, c].set_title(PRETTY[r], fontsize=10, color="#1f4e79")
    fig.suptitle(f"Spatial-latent LDM (w={w}): PLAN (even rows) and PROFILE (odd rows).\n"
                 "Left: real held-out. Right: samples per requested regime.",
                 fontsize=11, y=0.995)
    fig.text(0.5, 0.005, "Structure is visible as separated rotor clusters and a "
             "distinct fuselage profile, not as a solid mass.",
             ha="center", fontsize=8, color="#444")
    p1 = os.path.join(FIGS, "ldm_grid.png")
    fig.savefig(p1, dpi=125, bbox_inches="tight")
    plt.close(fig)

    # ---- panel B
    ev_path = os.path.join(DATA, "ldm_eval.json")
    if not os.path.exists(ev_path):
        print(f"wrote {p1} (no {ev_path} for panel B yet)")
        return 0
    ev = json.load(open(ev_path))
    blocks = ev["blocks"]

    names, lobes, hull = [], [], []
    order = ["real"] + [k for k in blocks if k != "real"]
    for k in order:
        b = blocks[k]
        names.append("real" if k == "real" else k.split("/")[-1].replace("_", "\n"))
        lobes.append(b["lobes"])
        hull.append(b["hull_fill"])
    x = np.arange(len(names))
    fig2, ax = plt.subplots(1, 2, figsize=(11, 4))
    cols = ["#8a4b08"] + ["#1f4e79"] * (len(names) - 1)
    ax[0].bar(x, lobes, color=cols, width=0.66)
    ax[0].axhline(blocks["real"]["lobes"], ls="--", lw=0.9, color="#8a4b08")
    ax[0].set_ylabel("plan lobes (erosion-2)")
    ax[0].set_title("A. Rotor clusters survive?")
    ax[1].bar(x, hull, color=cols, width=0.66)
    ax[1].axhline(blocks["real"]["hull_fill"], ls="--", lw=0.9, color="#8a4b08")
    ax[1].set_ylabel("hull fill (lower = deeper notches)")
    ax[1].set_title("B. Silhouette notches survive?")
    for a in ax:
        a.set_xticks(x)
        a.set_xticklabels(names, fontsize=7.5)
        a.spines[["top", "right"]].set_visible(False)
    fig2.text(0.5, -0.02, "Dashed line = the real held-out corpus mean. "
              "A generator that emits blobs loses both.", ha="center", fontsize=8,
              color="#444")
    fig2.tight_layout()
    p2 = os.path.join(FIGS, "ldm_structure.png")
    fig2.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"wrote {p1} and {p2}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, PROG)
    sys.exit(main())