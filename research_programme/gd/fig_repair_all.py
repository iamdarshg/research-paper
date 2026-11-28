"""Figure: what largest-component projection costs, on every sampler arm.

Built from `data/repair_all.json`, which is computed from the recorded binary populations
(`data/populations_s0.npz`) rather than from a fresh decoder run, so the figure and the table
in the manuscript cannot drift apart from the measurement.

Three panels, all per latent width, one line per sampler arm:
  (a) frac_single before -> after (paired markers: open = before, filled = after)
  (b) median fraction of voxels retained by the projection, with the worst single sample
      marked, which is where the raw arm at k=64 shows that the operation is not free
  (c) median identity IoU between the sample and its projection
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
FIGS = os.path.join(PROG, "figs")

ARMS = ["gauss", "raw", "white", "mean"]
LABEL = {"gauss": "Gaussian oracle", "raw": "raw DDPM", "white": "whitened DDPM",
         "mean": "constant (one repeated volume)"}
COLOR = {"gauss": "#1b6ca8", "raw": "#c0392b", "white": "#e67e22", "mean": "#7f8c8d"}
MARK = {"gauss": "o", "raw": "s", "white": "^", "mean": "D"}


def load():
    with open(os.path.join(DATA, "repair_all.json")) as f:
        d = json.load(f)
    per = {a: {"k": [], "before": [], "after": [], "vol": [], "vol_worst": [],
               "iou": [], "iou_worst": [], "empty": []} for a in ARMS}
    for r in d["rows"]:
        arm = r["arm"].split("_")[-1]
        if arm not in per:
            continue
        k = int(r["arm"].split("_k")[1].split("_")[0])
        p = per[arm]
        p["k"].append(k)
        p["before"].append(r["before"]["frac_single"])
        p["after"].append(r["after"]["frac_single"])
        p["vol"].append(r["vol_retained_median"])
        p["vol_worst"].append(r["vol_retained_min"])
        p["iou"].append(r["iou_identity_mean"])
        p["iou_worst"].append(r["iou_identity_min"])
        p["empty"].append(r["before"]["empty_frac"])
    for a in ARMS:
        for key in per[a]:
            per[a][key] = np.asarray(per[a][key], float)
    return per


def main():
    per = load()
    os.makedirs(FIGS, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.35))

    ax = axes[0]
    for a in ARMS:
        p = per[a]
        if p["k"].size == 0:
            continue
        ax.plot(p["k"], p["before"], ls="--", lw=1.1, marker=MARK[a], ms=5,
                mfc="none", mec=COLOR[a], color=COLOR[a], label=f"{LABEL[a]}, before")
        ax.plot(p["k"], p["after"], ls="-", lw=1.4, marker=MARK[a], ms=5,
                color=COLOR[a], label=f"{LABEL[a]}, after" if a == "gauss" else None)
    ax.axhline(1.0, color="k", lw=0.9, ls=":", label="corpus")
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32, 64])
    ax.set_xticklabels(["2", "4", "8", "16", "32", "64"])
    ax.set_xlabel("latent width $k$")
    ax.set_ylabel("single-component fraction")
    ax.set_title("(a) connectivity before (open) / after (filled)", fontsize=9)
    ax.set_ylim(-0.05, 1.12)
    ax.legend(fontsize=6.2, loc="lower left", framealpha=0.9)

    ax = axes[1]
    for a in ARMS:
        p = per[a]
        if p["k"].size == 0:
            continue
        ax.plot(p["k"], p["vol"], ls="-", lw=1.4, marker=MARK[a], ms=5, color=COLOR[a],
                label=LABEL[a])
        ax.fill_between(p["k"], p["vol_worst"], p["vol"], color=COLOR[a], alpha=0.13, lw=0)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32, 64])
    ax.set_xticklabels(["2", "4", "8", "16", "32", "64"])
    ax.set_xlabel("latent width $k$")
    ax.set_ylabel("voxels retained by projection")
    ax.set_title("(b) median retention, band = worst sample", fontsize=9)
    ax.set_ylim(0.15, 1.04)
    ax.axhline(1.0, color="k", lw=0.8, ls=":")

    ax = axes[2]
    for a in ARMS:
        p = per[a]
        if p["k"].size == 0:
            continue
        ax.plot(p["k"], p["iou"], ls="-", lw=1.4, marker=MARK[a], ms=5, color=COLOR[a],
                label=LABEL[a])
        ax.fill_between(p["k"], p["iou_worst"], p["iou"], color=COLOR[a], alpha=0.13, lw=0)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32, 64])
    ax.set_xticklabels(["2", "4", "8", "16", "32", "64"])
    ax.set_xlabel("latent width $k$")
    ax.set_ylabel("identity IoU")
    ax.set_title("(c) median identity IoU, band = worst sample", fontsize=9)
    ax.set_ylim(0.15, 1.04)
    ax.axhline(1.0, color="k", lw=0.8, ls=":")

    for ax in axes:
        ax.grid(alpha=0.22, lw=0.5)
        ax.tick_params(labelsize=7.5)
    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"fig_repair_all.{ext}"), dpi=190,
                    bbox_inches="tight")
    print("wrote figs/fig_repair_all.pdf and .png")


if __name__ == "__main__":
    main()