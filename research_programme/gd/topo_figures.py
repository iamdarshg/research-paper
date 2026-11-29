"""Figures for the topological-integrity results.

Reads only recorded JSON on disk; every panel is skipped (with a printed reason) if its
source file or field is absent, so a figure can never silently show a stale or invented
number.

Panels
  fig_topo_census      frac_single_component: corpus / recon / oracle / raw / white vs k
  fig_topo_threshold   frac_single vs logit threshold, with occupancy on a twin axis
  fig_topo_repair      before/after largest-component projection: connectivity vs volume kept
  fig_blindness        corruption calibration: frac_single vs standard metrics
  fig_capacity         fixed-k capacity/training sweep: IoU and connectivity

Writes figs/*.pdf and figs/*.png plus tables/*.tex.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DATA = os.path.join(PROG, "data")
FIGS = os.path.join(PROG, "figs")
TABLES = os.path.join(PROG, "tables")
os.makedirs(FIGS, exist_ok=True)
os.makedirs(TABLES, exist_ok=True)

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "figure.dpi": 200, "savefig.bbox": "tight", "axes.grid": True,
    "grid.alpha": 0.25, "grid.linewidth": 0.4,
    "axes.spines.top": False, "axes.spines.right": False,
})

C = {"corpus": "#111111", "recon": "#1f77b4", "gauss": "#2ca02c",
     "raw": "#d62728", "white": "#ff7f0e", "mean": "#9467bd"}


def load(name):
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        print(f"  SKIP {name}: absent")
        return None
    with open(p) as f:
        return json.load(f)


def save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIGS, f"{stem}.{ext}"))
    plt.close(fig)
    print(f"  wrote figs/{stem}.pdf/.png")


# ---------------------------------------------------------------------------
def _census_index(d):
    """Aggregate the connectivity census over training seeds.

    Layout: {res, nsamp, reference:{corpus_train,corpus_val}, rows:[{k, seed, recon_val,
    recon_train, gen:{mean,gauss,raw,white}}]}. Multiple rows may share a k (one per seed);
    we average the per-arm quantities over seeds and carry the seed-to-seed standard
    deviation so the figure can show it. Returns (ks, cells, stds) where cells[k][arm] is a
    dict of meaned scalar fields and stds[k][arm] maps field -> sd over seeds.
    """
    rows = d.get("rows") or []
    if not rows:
        return [], {}, {}
    buckets = {}
    for r in rows:
        k = int(r["k"])
        b = buckets.setdefault(k, {})
        b.setdefault("recon", []).append(r.get("recon_val", {}))
        for a, v in (r.get("gen") or {}).items():
            b.setdefault(a, []).append(v)
    cells, stds = {}, {}
    for k, b in buckets.items():
        cells[k], stds[k] = {}, {}
        for a, lst in b.items():
            keys = [kk for kk in lst[0] if isinstance(lst[0][kk], (int, float))]
            cells[k][a] = {kk: float(np.mean([x.get(kk, np.nan) for x in lst])) for kk in keys}
            stds[k][a] = {kk: float(np.std([x.get(kk, np.nan) for x in lst], ddof=1))
                          if len(lst) > 1 else 0.0 for kk in keys}
            cells[k][a]["_n_seeds"] = len(lst)
    return sorted(cells), cells, stds


def _corpus_val(d):
    return (d.get("reference") or {}).get("corpus_val") or {}


def fig_census():
    d = load("connectivity_all3.json") or load("connectivity.json")
    if not d:
        return
    ks, cells, stds = _census_index(d)
    if not ks:
        print("  SKIP fig_topo_census: no rows")
        return
    arms = ["recon", "gauss", "raw", "white"]
    have = [a for a in arms if all(a in cells[k] for k in ks)]
    if not have:
        print("  SKIP fig_topo_census: no arm present at every k")
        return

    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
    nseed = max((cells[ks[0]][a].get("_n_seeds", 1) for a in have), default=1)
    for a in have:
        y = [cells[k][a]["frac_single_component"] for k in ks]
        e = [stds[k].get(a, {}).get("frac_single_component", 0.0) for k in ks]
        if any(e):
            ax[0].errorbar(ks, y, yerr=e, fmt="o-", color=C[a], label=a, ms=3.5, lw=1.2,
                           capsize=2, elinewidth=0.8)
        else:
            ax[0].plot(ks, y, "o-", color=C[a], label=a, ms=3.5, lw=1.2)
    corp = _corpus_val(d)
    if corp and "frac_single_component" in corp:
        ax[0].axhline(corp["frac_single_component"], color=C["corpus"], ls="--", lw=1.2,
                      label="corpus (held-out)")
    ax[0].set_xscale("log", base=2)
    ax[0].set_xticks(ks)
    ax[0].set_xticklabels([str(k) for k in ks])
    ax[0].set_xlabel("latent width $k$")
    ax[0].set_ylabel("frac. single connected component")
    ax[0].set_ylim(-0.03, 1.03)
    ax[0].set_title("Topological integrity vs latent width")
    ax[0].legend(frameon=False, loc="lower right")

    for a in have:
        y = [cells[k][a]["ncomp_mean"] for k in ks]
        ax[1].plot(ks, y, "o-", color=C[a], label=a, ms=3.5, lw=1.2)
    ax[1].set_xscale("log", base=2)
    ax[1].set_xticks(ks)
    ax[1].set_xticklabels([str(k) for k in ks])
    ax[1].set_xlabel("latent width $k$")
    ax[1].set_ylabel("mean components per sample")
    ax[1].set_title("Component count")
    ax[1].legend(frameon=False, loc="upper left")
    save(fig, "fig_topo_census")


# ---------------------------------------------------------------------------
def fig_threshold():
    d = load("robustness.json")
    if not d or "A_threshold" not in d:
        print("  SKIP fig_topo_threshold: no A_threshold")
        return
    ks = sorted((int(k[1:]) for k in d["A_threshold"]))
    pick = [k for k in ks if k in (4, 16, 32, 64)] or ks[:4]
    fig, ax = plt.subplots(1, len(pick), figsize=(1.75 * len(pick), 2.3), sharey=True)
    if len(pick) == 1:
        ax = [ax]
    for i, k in enumerate(pick):
        e = d["A_threshold"][f"k{k}"]
        for arm, mk in (("recon", "o"), ("gauss", "s")):
            th = [r["thr"] for r in e[arm]]
            fs = [r["frac_single"] for r in e[arm]]
            oc = [r["occ_mean"] for r in e[arm]]
            ax[i].plot(th, fs, mk + "-", color=C[arm], ms=3, lw=1.2, label=arm)
            ax[i].plot(th, np.array(oc) / 0.03 * 0.5, ":", color=C[arm], lw=0.9, alpha=0.75)
        ax[i].axvline(0.0, color="0.6", lw=0.7)
        ax[i].set_title(f"$k={k}$")
        ax[i].set_xlabel("logit threshold")
        if i == 0:
            ax[i].set_ylabel("frac. single comp.")
            ax[i].legend(frameon=False, loc="upper right")
    fig.suptitle("Threshold sensitivity: solid = connectivity, dotted = occupancy / 0.03 x 0.5",
                 y=1.02, fontsize=8)
    save(fig, "fig_topo_threshold")


# ---------------------------------------------------------------------------
def fig_repair():
    d = load("repair.json")
    if not d or "Q2_repair" not in d:
        print("  SKIP fig_topo_repair: no Q2_repair")
        return
    ks = sorted((int(k[1:]) for k in d["Q2_repair"]))
    before = [d["Q2_repair"][f"k{k}"]["gen_before"]["frac_single"] for k in ks]
    after = [d["Q2_repair"][f"k{k}"]["gen_after"]["frac_single"] for k in ks]
    vol = [d["Q2_repair"][f"k{k}"]["volume_retained"] for k in ks]
    par_b = [d["Q2_repair"][f"k{k}"]["gen_before"]["mean_pair_iou"] for k in ks]
    par_a = [d["Q2_repair"][f"k{k}"]["gen_after"]["mean_pair_iou"] for k in ks]

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
    x = np.arange(len(ks))
    ax[0].bar(x - 0.19, before, 0.38, color="#d62728", label="generated")
    ax[0].bar(x + 0.19, after, 0.38, color="#2ca02c", label="after projection")
    ax[0].set_xticks(x)
    ax[0].set_xticklabels([f"$k{{=}}{k}$" for k in ks])
    ax[0].set_ylabel("frac. single component")
    ax[0].set_ylim(0, 1.05)
    ax[0].set_title("Connectivity repaired")
    ax[0].legend(frameon=False, loc="lower right")

    ax[1].bar(x, vol, 0.55, color="#1f77b4")
    ax[1].axhline(1.0, color="0.4", ls="--", lw=0.8)
    ax[1].set_xticks(x)
    ax[1].set_xticklabels([f"$k{{=}}{k}$" for k in ks])
    ax[1].set_ylim(0.9, 1.02)
    ax[1].set_ylabel("voxel volume retained")
    ax[1].set_title("Cost of projection")

    ax[2].plot(ks, par_b, "o-", color="#d62728", ms=3.5, label="generated")
    ax[2].plot(ks, par_a, "s--", color="#2ca02c", ms=3.5, label="after projection")
    ax[2].set_xscale("log", base=2)
    ax[2].set_xticks(ks)
    ax[2].set_xticklabels([str(k) for k in ks])
    ax[2].set_xlabel("latent width $k$")
    ax[2].set_ylabel("mean pairwise IoU")
    ax[2].set_title("Diversity unaffected")
    ax[2].legend(frameon=False)
    save(fig, "fig_topo_repair")


# ---------------------------------------------------------------------------
def fig_blindness():
    d = load("blindness.json")
    if not d or "slit" not in d:
        print("  SKIP fig_blindness: no slit data")
        return
    s = d["slit"]
    w = [r["width"] for r in s]
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4))
    ax[0].plot(w, [r["frac_single"] for r in s], "o-", color="#d62728", ms=3.5,
               lw=1.4, label="frac. single component")
    ax[0].axhline(1.0, color="0.5", ls="--", lw=0.7)
    ax[0].set_xlabel("slit width (voxels)")
    ax[0].set_ylabel("frac. single component")
    ax[0].set_ylim(-0.05, 1.08)
    ax[0].set_title("A 1-voxel slit destroys topology")
    ax[0].legend(frameon=False, loc="center right")

    ax[1].plot(w, [r["voxel_accuracy"] for r in s], "o-", color="#1f77b4", ms=3.5,
               lw=1.4, label="per-voxel accuracy")
    ax[1].plot(w, [r["iou_vs_clean"] for r in s], "s-", color="#2ca02c", ms=3.5,
               lw=1.4, label="IoU vs clean")
    ax[1].plot(w, [r["volume_ratio"] for r in s], "^--", color="#ff7f0e", ms=3.5,
               lw=1.1, label="volume ratio")
    ax[1].set_xlabel("slit width (voxels)")
    ax[1].set_ylabel("metric value")
    ax[1].set_ylim(0.35, 1.02)
    ax[1].set_title("Standard metrics barely move")
    ax[1].legend(frameon=False, loc="lower left")
    save(fig, "fig_blindness")


# ---------------------------------------------------------------------------
def fig_capacity():
    d = load("capacity.json")
    if not d or not d.get("cells"):
        print("  SKIP fig_capacity: no cells")
        return
    cells = d["cells"]
    bases = sorted({c["base"] for c in cells})
    eps = sorted({c["epochs"] for c in cells})
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
    for j, b in enumerate(bases):
        sub = sorted([c for c in cells if c["base"] == b], key=lambda c: c["epochs"])
        if len(sub) < 2:
            continue
        e = [c["epochs"] for c in sub]
        ax[0].plot(e, [c["recon_iou"] for c in sub], "o-", ms=3, lw=1.1,
                   label=f"base {b}")
        ax[1].plot(e, [c["recon_conn"]["frac_single"] for c in sub], "o-", ms=3, lw=1.1,
                   label=f"base {b}")
        ax[2].plot(e, [c["gauss_conn"]["frac_single"] for c in sub], "o-", ms=3, lw=1.1,
                   label=f"base {b}")
    ref = d.get("corpus", {}).get("frac_single")
    for a in ax[1:]:
        if ref is not None:
            a.axhline(ref, color="0.4", ls="--", lw=0.8)
        a.set_ylim(0, 1.05)
    ax[0].set_ylabel("reconstruction IoU")
    ax[1].set_ylabel("recon frac. single comp.")
    ax[2].set_ylabel("oracle frac. single comp.")
    for i, a in enumerate(ax):
        a.set_xlabel("training epochs")
        a.set_title(["Reconstruction improves", "Recon connectivity",
                     "Oracle connectivity"][i])
    ax[0].legend(frameon=False, fontsize=6)
    save(fig, "fig_capacity")


# ---------------------------------------------------------------------------
def tables():
    lines = []
    d = load("connectivity_all3.json") or load("connectivity.json")
    if d:
        ks, cells, stds = _census_index(d)
        arms = [a for a in ("recon", "gauss", "raw", "white")
                if ks and all(a in cells[k] for k in ks)]
        if arms:
            lines.append(r"\begin{tabular}{r" + "r" * len(arms) + "}")
            lines.append(r"\toprule")
            lines.append(r"$k$ & " + " & ".join(arms) + r" \\")
            lines.append(r"\midrule")
            for k in ks:
                row = [f"{cells[k][a]['frac_single_component']:.3f}" for a in arms]
                lines.append(f"{k} & " + " & ".join(row) + r" \\")
            corp = _corpus_val(d)
            if corp and "frac_single_component" in corp:
                lines.append(r"\midrule")
                lines.append("corpus & " + " & ".join(
                    [f"{corp['frac_single_component']:.3f}"] * len(arms)) + r" \\")
            lines.append(r"\bottomrule")
            lines.append(r"\end{tabular}")
    if lines:
        p = os.path.join(TABLES, "tab_topo_census.tex")
        with open(p, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"  wrote tables/tab_topo_census.tex")

    # blindness table.
    # PREFER the full held-out cohort: `blindness.json` is a 96-shape subsample, and the
    # surrounding prose quotes the 831-shape run. Quoting the subsample under a caption that
    # sits next to full-cohort numbers is the kind of provenance mismatch that is invisible
    # in the PDF and wrong in the artefact, so the full run wins whenever it exists. It has no
    # `mean_pair_iou` column, so that column is carried from the subsample only when the
    # subsample covers the same widths, and is dropped otherwise rather than silently mixed.
    bf = load("blindness_full.json")
    bs = load("blindness.json")
    rows = None
    if bf:
        widths = sorted(bf.keys(), key=lambda w: int(w))
        # `mean_pair_iou` exists only in the 96-shape subsample. Carrying it beside
        # full-cohort columns would put two different n in one table with nothing in the
        # layout to say so, so it is dropped unless the full record itself supplies it.
        pair = {}
        keep_pair = all("mean_pair_iou" in bf[w] for w in widths)
        if keep_pair:
            L = [r"\begin{tabular}{rrrrrr}", r"\toprule",
                 r"width & frac.\ single & accuracy & IoU & volume & mean pair IoU \\",
                 r"\midrule"]
        else:
            L = [r"\begin{tabular}{rrrrr}", r"\toprule",
                 r"width & frac.\ single & accuracy & IoU & volume \\",
                 r"\midrule"]
        for w in widths:
            r = bf[w]
            line = (f"{w} & {r['single']:.3f} & {r['acc']:.5f} & "
                    f"{r['iou']:.3f} & {r['vol']:.3f}")
            if keep_pair:
                line += f" & {bf[w]['mean_pair_iou']:.3f}"
            L.append(line + r" \\")
        L += [r"\bottomrule", r"\end{tabular}"]
        rows = L
        src = "blindness_full.json"
    if rows is None and bs and bs.get("slit"):
        L = [r"\begin{tabular}{rrrrrr}", r"\toprule",
             r"width & frac.\ single & accuracy & IoU & volume & mean pair IoU \\",
             r"\midrule"]
        for r in bs["slit"]:
            L.append(f"{r['width']} & {r['frac_single']:.3f} & {r['voxel_accuracy']:.5f} & "
                     f"{r['iou_vs_clean']:.3f} & {r['volume_ratio']:.3f} & "
                     f"{r['mean_pair_iou']:.3f} " + r"\\")
        L += [r"\bottomrule", r"\end{tabular}"]
        rows = L
        src = "blindness.json (96-shape subsample)"
    if rows is not None:
        with open(os.path.join(TABLES, "tab_blindness.tex"), "w") as f:
            f.write("\n".join(rows) + "\n")
        print(f"  wrote tables/tab_blindness.tex from {src}")


def main():
    print("figures:")
    fig_census()
    fig_threshold()
    fig_repair()
    fig_blindness()
    fig_capacity()
    print("tables:")
    tables()


if __name__ == "__main__":
    main()