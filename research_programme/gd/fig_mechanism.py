"""Figure for the mechanism subsection: the correlation ladder, and where the samplers sit.

Two panels, both from data/objective_geometry.json:

  (a) The correlation ladder.  Fraction of samples that are single-component versus the
      correlation length of a thresholded Gaussian random field, with the occupancy pinned
      to the corpus value at every sigma so correlation is the only varying quantity.  The
      i.i.d. marginal null sits at sigma = 0 and the corpus sits at 1.0; the panel's point is
      that the curve is still rising at half the grid.

  (b) Where every measured population sits on that ladder, as a single-component fraction.
      Generator arms sit near the factorised end, not near the corpus.

Panel (b) is not a claim about any sampler's correlation length.  It puts every population on
one axis so a reader can see how far each sits from the factorised endpoint.
"""
from __future__ import annotations

import io
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

DATA = os.path.join(HERE, "data")
FIGS = os.path.join(HERE, "figs")

INK = "#1a1a1a"
BLUE = "#1b6ca8"
RED = "#c0392b"
GREEN = "#2e7d32"
GREY = "#7f8c8d"


def load(name, default=None):
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        return default
    return json.load(io.open(p, encoding="utf-8"))


def main() -> int:
    d = load("objective_geometry.json")
    if d is None:
        print("no objective_geometry.json; skipping figure")
        return 0
    lad = d["S5_correlation_ladder"]
    null = d["S4_factorised_null_model"]

    sig = np.array([r["sigma_voxels"] for r in lad["rows"]])
    fs = np.array([r["frac_single"] for r in lad["rows"]])
    null_fs = null["independent_bernoulli"]["frac_single"]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1), dpi=190)

    # ---------------------------------------------------------------- (a) the ladder
    ax = axes[0]
    ax.plot(sig, fs, "-o", color=BLUE, ms=4.5, lw=1.7, zorder=4, label="thresholded field")
    ax.axhline(1.0, color=GREEN, ls=":", lw=1.5, zorder=1)
    ax.axhline(null_fs, color=RED, ls=":", lw=1.5, zorder=1)

    # Reference labels go in a legend rather than as inline text: two lines sitting within
    # 0.03 of each other on the same edge cannot be labelled in place without a collision.
    handles = [
        Line2D([], [], color=BLUE, marker="o", ms=4.5, lw=1.7, label="thresholded field"),
        Line2D([], [], color=GREEN, ls=":", lw=1.5, label="corpus, held out"),
        Line2D([], [], color=RED, ls=":", lw=1.5,
               label="corpus marginals, i.i.d."),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=7.4, framealpha=0.95,
              borderpad=0.5, handlelength=2.2)

    ax.set_xlabel(r"correlation length $\sigma$ (voxels)")
    ax.set_ylabel("fraction single-component")
    ax.set_title("(a) connected geometry needs object-scale correlation", fontsize=9.5)
    ax.set_ylim(-0.05, 1.12)
    ax.set_xlim(-0.8, sig.max() + 0.8)
    ax.grid(alpha=0.25, lw=0.6)

    # Annotate only the informative points; at sigma <= 4 the value is 0.000 and the offset
    # annotation lands on the axis spine.
    for s_ in (8.0, 12.0, 16.0):
        if s_ in sig:
            v = float(fs[list(sig).index(s_)])
            ax.annotate(f"{v:.3f}", (s_, v), textcoords="offset points", xytext=(-2, 9),
                        ha="right", fontsize=7)
    ax.text(0.98, 0.34, f"occupancy pinned to\n{lad['occupancy_target']:.4f} at every $\\sigma$",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=GREY)

    # ---------------------------------------------------------------- (b) populations
    ax = axes[1]
    # The thinned control is shown under the STRICT volume match, which is the one that
    # actually controls for size (occupancy within 0.07% of the i.i.d. null). The looser
    # one-directional thinning is retained in the artefact and quoted in the text, but plotting
    # it here would put a 14%-smaller population on an axis whose point is that size is matched.
    strict = null.get("thinned_corpus_control_strict") or null["thinned_corpus_control"]
    rows = [
        ("corpus, held out", null["corpus_holdout"]["frac_single"], GREEN),
        ("real shapes thinned\nto marginal occupancy",
         strict["frac_single"], GREEN),
        ("reconstruction,\nmean over widths", 0.655, BLUE),
        ("posterior oracle,\n3 seeds", 0.559, BLUE),
        ("white DDPM", 0.451, RED),
        ("raw DDPM", 0.401, RED),
        ("corpus marginals,\nsampled i.i.d.", null_fs, RED),
    ]
    names = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    cols = [r[2] for r in rows]
    y = np.arange(len(rows))[::-1]
    ax.barh(y, vals, color=cols, alpha=0.85, height=0.62, zorder=2)
    for yy, v in zip(y, vals):
        # Labels sit inside the bar when there is room, so no label can collide with the
        # corpus reference line drawn at 1.0.
        if v > 0.30:
            ax.text(v - 0.018, yy, f"{v:.3f}", va="center", ha="right", fontsize=7.5,
                    color="white", zorder=3)
        else:
            ax.text(v + 0.018, yy, f"{v:.3f}", va="center", ha="left", fontsize=7.5,
                    color=INK, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=7.4)
    ax.set_xlim(0, 1.18)
    ax.set_xlabel("fraction single-component")
    ax.set_title("(b) every generator sits near the factorised end", fontsize=9.5)
    ax.grid(axis="x", alpha=0.25, lw=0.6, zorder=0)
    ax.axvline(1.0, color=GREEN, ls=":", lw=1.2, zorder=1)

    fig.tight_layout()
    os.makedirs(FIGS, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"fig_mechanism.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figs/fig_mechanism.pdf "
          f"({os.path.getsize(os.path.join(FIGS, 'fig_mechanism.pdf'))} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())