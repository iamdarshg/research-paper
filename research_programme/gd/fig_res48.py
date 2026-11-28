"""Regenerate figs/fig_res48.pdf/.png: does the dissociation survive a harder grid?

Two panels, one message. Panel (a) puts reconstruction and the Gaussian oracle side by side
at both resolutions against held-out corpus, so a reader can see that raising resolution
lowers BOTH absolute values while leaving the corpus at 1.000 - i.e. the deficit grows rather
than shrinks when the task gets harder. Panel (b) plots the reconstruction-minus-oracle
difference per width, because the 32^3 story was "reconstruction is better than the oracle,
so the oracle is not the binding constraint"; at 48^3 that ordering INVERTS at the smallest
width, which is a finding about the axis rather than about the model.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PROG, "data")
FIGS = os.path.join(PROG, "figs")
KS = [2, 4, 8, 16, 32, 64]

C_RECON = "#1b6ca8"
C_ORACLE = "#c0392b"
C_CORPUS = "#2c3e50"


def main():
    c48 = json.load(open(os.path.join(DATA, "census48.json")))
    c32 = json.load(open(os.path.join(DATA, "connectivity_all3.json")))
    o32 = json.load(open(os.path.join(DATA, "oracle_ci.json")))
    o48 = json.load(open(os.path.join(DATA, "oracle_ci_48.json")))

    r32 = []
    g32 = []
    for k in KS:
        rows = [r for r in c32["rows"] if r["k"] == k]
        r32.append(np.mean([r["recon_val"]["frac_single_component"] for r in rows]))
        g32.append(np.mean([r["gen"]["gauss"]["frac_single_component"] for r in rows]))
    r48 = [c48["recon_per_width"][str(k)]["mean"] for k in KS]
    g48 = [c48["by_width"][str(k)]["gauss"]["frac_single_mean"] for k in KS]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))

    ax = axes[0]
    x = np.arange(len(KS))
    w = 0.20
    ax.bar(x - 1.5 * w, r32, w, color=C_RECON, label=r"recon, $32^3$")
    ax.bar(x - 0.5 * w, g32, w, color=C_ORACLE, alpha=0.55, label=r"oracle, $32^3$")
    ax.bar(x + 0.5 * w, r48, w, color=C_RECON, alpha=0.45, hatch="//", label=r"recon, $48^3$")
    ax.bar(x + 1.5 * w, g48, w, color=C_ORACLE, alpha=0.25, hatch="//", label=r"oracle, $48^3$")
    ax.axhline(1.0, color=C_CORPUS, ls=":", lw=1.4)
    ax.text(len(KS) - 0.5, 1.02, "held-out corpus", ha="right", va="bottom",
            fontsize=8, color=C_CORPUS)
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in KS])
    ax.set_xlabel("latent width $k$")
    ax.set_ylabel("single-component fraction")
    ax.set_ylim(0, 1.12)
    ax.set_title("(a) raising resolution lowers both, corpus unchanged", fontsize=10)
    ax.legend(fontsize=7.0, ncol=2, frameon=True, framealpha=0.92, edgecolor="0.8",
              loc="upper center", bbox_to_anchor=(0.5, -0.16))
    ax.grid(axis="y", alpha=0.25, lw=0.5)

    ax = axes[1]
    d32 = np.array(r32) - np.array(g32)
    d48 = np.array(r48) - np.array(g48)
    ax.plot(KS, d32, "o-", color=C_RECON, lw=1.6, ms=5, label=r"$32^3$")
    ax.plot(KS, d48, "s--", color=C_ORACLE, lw=1.6, ms=5, label=r"$48^3$")
    ax.axhline(0.0, color="k", lw=0.9)
    ax.fill_between(KS, 0, d48, where=d48 < 0, color=C_ORACLE, alpha=0.15,
                    interpolate=True)
    ax.set_xscale("log", base=2)
    ax.set_xticks(KS)
    ax.set_xticklabels([str(k) for k in KS])
    ax.set_xlabel("latent width $k$")
    ax.set_ylabel(r"recon $-$ oracle", fontsize=9)
    ax.set_title("(b) the ordering is not stable across resolution", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25, lw=0.5)
    i = int(np.argmin(d48))
    neg48 = [KS[j] for j in range(len(KS)) if d48[j] < 0]
    neg32 = [KS[j] for j in range(len(KS)) if d32[j] < 0]
    ax.text(0.98, 0.06,
            f"below zero: $32^3$ k={neg32};  $48^3$ k={neg48}",
            transform=ax.transAxes, fontsize=7.5, color="0.25",
            va="bottom", ha="right")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"fig_res48.{ext}"), dpi=190, bbox_inches="tight")
    plt.close(fig)

    i32 = int(np.argmin(d32))
    print(f"wrote figs/fig_res48.pdf/.png")
    print(f"  32^3 recon-oracle min {d32[i32]:+.3f} at k={KS[i32]}, all negative? {bool((d32 < 0).all())}")
    print(f"  48^3 recon-oracle min {d48[i]:+.3f} at k={KS[i]}, "
          f"negative widths: {[KS[j] for j in range(len(KS)) if d48[j] < 0]}")


if __name__ == "__main__":
    main()