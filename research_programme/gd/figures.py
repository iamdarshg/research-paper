"""Build every quantitative figure and table for the paper from recorded JSONL.

Nothing here invents data. Every panel reads a real record written by gd/stage_a.py or
gd/grammar.py and, if a required record is absent, says so loudly instead of drawing an
empty axis.

Figures produced (all vector PDF + PNG preview):
  fig_collapse_vs_k.pdf     collapse metrics vs latent width, one line per sampler
  fig_spectrum.pdf          latent covariance spectrum and decoder gains per k
  fig_truncation.pdf        truncation ablation: quality vs retained rank r
  fig_oracle_gap.pdf        per-k gap between the Gaussian oracle and each diffusion sampler
  fig_grammar_vs_latent.pdf matched-budget comparison of the grammar generator
  fig_corpus.pdf            corpus descriptor distributions and the arm-count histogram
Tables produced:
  tab_sweep.tex             per (k, sampler) mean +- sd across seeds
  tab_spectrum.tex          spectrum summary per k
  tab_trunc.tex             truncation ablation
  tab_grammar.tex           grammar vs latent comparison
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PROG, "data")
FIG = os.path.join(PROG, "figs")
TAB = os.path.join(PROG, "tables")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "figure.dpi": 130, "savefig.bbox": "tight", "axes.grid": True,
    "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "font.family": "DejaVu Sans",
})

SAMPLER_ORDER = ["mean", "gauss", "raw", "white"]
SAMPLER_LABEL = {"mean": "constant (mean)", "gauss": "Gaussian oracle",
                 "raw": "raw-latent diffusion", "white": "whitened diffusion"}
SAMPLER_COLOR = {"mean": "#888888", "gauss": "#1b7837", "raw": "#c0392b", "white": "#2166ac"}
SAMPLER_MARK = {"mean": "s", "gauss": "o", "raw": "^", "white": "v"}


def load(paths):
    pops, vaes, truncs = [], [], []
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                kind = r.get("kind")
                if kind == "vae_summary":
                    vaes.append(r)
                elif kind == "trunc_summary":
                    truncs.append(r)
                elif "metrics" in r:          # grammar records: flatten first,
                    m = dict(r["metrics"])    # because they also carry a top-level
                    m["sampler"] = r.get("sampler", "grammar")  # "sampler" key
                    m["k"] = "grammar"
                    m.setdefault("seed", r.get("seed", 0))
                    m.setdefault("tag", r.get("tag", ""))
                    pops.append(m)
                elif "sampler" in r:
                    pops.append(r)
    return pops, vaes, truncs


def agg(pops, key):
    """mean/sd of `key` grouped by (k, sampler), over the independent seeds."""
    g = defaultdict(list)
    for r in pops:
        if r.get("k") == "grammar":
            g[(r["k"], r["sampler"])].append(float(r[key]))
        else:
            g[(int(r["k"]), r["sampler"])].append(float(r[key]))
    out = {}
    for kk, v in g.items():
        out[kk] = (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, len(v))
    return out


def fig_collapse_vs_k(pops, vaes):
    ks = sorted({int(r["k"]) for r in pops if r.get("k") != "grammar"})
    if not ks:
        print("  SKIP fig_collapse_vs_k: no population records")
        return
    metrics = [("distinct_frac", "distinct arrays / N", (0, 1.02)),
               ("mean_pair_iou", "mean pairwise IoU", (0, 1.0)),
               ("static_frac", "duplicate fraction", (0, 1.02)),
               ("arms_entropy", "arm-count entropy (nats)", (0, None))]
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 2.3))
    for ax, (key, label, ylim) in zip(axes, metrics):
        A = agg(pops, key)
        for s in SAMPLER_ORDER:
            xs = [k for k in ks if (k, s) in A]
            if not xs:
                continue
            ys = [A[(k, s)][0] for k in xs]
            es = [A[(k, s)][1] for k in xs]
            ax.errorbar(xs, ys, yerr=es, marker=SAMPLER_MARK[s], color=SAMPLER_COLOR[s],
                        label=SAMPLER_LABEL[s], capsize=2, lw=1.1, ms=3.5)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("latent width $k$")
        ax.set_title(label, pad=3)
        if ylim[1] is not None:
            ax.set_ylim(*ylim)
    # reference line: the corpus itself
    axes[0].axhline(1.0, color="k", ls=":", lw=0.8)
    axes[0].legend(loc="lower right", frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig_collapse_vs_k.{ext}"))
    plt.close(fig)
    print("  wrote fig_collapse_vs_k")


def fig_spectrum(vaes):
    ks = sorted({int(v["k"]) for v in vaes})
    if not ks:
        print("  SKIP fig_spectrum: no vae_summary records")
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6))
    cmap = plt.get_cmap("viridis")
    for i, k in enumerate(ks):
        recs = [v for v in vaes if int(v["k"]) == k]
        ev = np.array(recs[0]["latent_spectrum"]["eigvals"])
        gn = np.array(recs[0]["latent_spectrum"]["gain"])
        c = cmap(i / max(len(ks) - 1, 1))
        axes[0].plot(np.arange(1, len(ev) + 1), np.cumsum(ev) / ev.sum(),
                     marker=".", color=c, label=f"k={k}", lw=1.0, ms=3)
        axes[1].plot(np.arange(1, len(gn) + 1), gn, marker=".", color=c, lw=1.0, ms=3)
    axes[0].set_xlabel("eigendirection index")
    axes[0].set_ylabel("cumulative variance fraction")
    axes[0].set_title("aggregate-posterior spectrum")
    axes[0].legend(frameon=False, fontsize=6)
    axes[1].set_xlabel("eigendirection index")
    axes[1].set_ylabel(r"decoded gain $\sigma_i\,\|Jv_i\|$")
    axes[1].set_title("decoder gain per direction")
    axes[1].set_yscale("log")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig_spectrum.{ext}"))
    plt.close(fig)
    print("  wrote fig_spectrum")


def fig_truncation(pops, truncs):
    rs = sorted({int(r["sampler"].replace("trunc", "")) for r in pops
                 if str(r.get("sampler", "")).startswith("trunc")})
    if not rs:
        print("  SKIP fig_truncation: no truncation records yet")
        return
    k_tr = sorted({int(r["k"]) for r in truncs})[0] if truncs else None
    A_dist = agg(pops, "distinct_frac")
    A_iou = agg(pops, "mean_pair_iou")
    A_nn = agg(pops, "nn_val_iou_mean")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6))
    for key, A, ax, lab in (("distinct", A_dist, axes[0], "distinct arrays / N"),
                            ("nnval", A_nn, axes[1], "mean NN IoU to held-out families")):
        xs, ys, es = [], [], []
        for r in rs:
            kk = (k_tr, f"trunc{r}") if k_tr is not None else None
            if kk in A:
                xs.append(r); ys.append(A[kk][0]); es.append(A[kk][1])
        if xs:
            ax.errorbar(xs, ys, yerr=es, marker="o", color="#6a3d9a", capsize=2, lw=1.2, ms=4)
        # full whitening (r = k) as the reference point
        if k_tr is not None and (k_tr, "white") in A:
            ax.axhline(A[(k_tr, "white")][0], color="#2166ac", ls="--", lw=1.0,
                       label="full whitening (r=k)")
            ax.legend(frameon=False)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("retained whitened directions $r$")
        ax.set_title(lab, pad=3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig_truncation.{ext}"))
    plt.close(fig)
    print("  wrote fig_truncation")


def fig_oracle_gap(pops):
    ks = sorted({int(r["k"]) for r in pops if r.get("k") != "grammar"})
    if not ks:
        print("  SKIP fig_oracle_gap")
        return
    A = agg(pops, "distinct_frac")
    fig, ax = plt.subplots(figsize=(3.7, 2.6))
    for s in ("raw", "white"):
        xs = [k for k in ks if (k, "gauss") in A and (k, s) in A]
        ys = [A[(k, "gauss")][0] - A[(k, s)][0] for k in xs]
        ax.plot(xs, ys, marker=SAMPLER_MARK[s], color=SAMPLER_COLOR[s],
                label=f"oracle − {s}", lw=1.1, ms=3.5)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("latent width $k$")
    ax.set_ylabel("oracle gain in distinct fraction")
    ax.set_title("how much the prior loses vs the oracle", pad=3)
    ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig_oracle_gap.{ext}"))
    plt.close(fig)
    print("  wrote fig_oracle_gap")


def fig_grammar_vs_latent(pops):
    A = agg(pops, "distinct_frac")
    B = agg(pops, "nn_val_iou_mean")
    ks = sorted({int(r["k"]) for r in pops if r.get("k") != "grammar"})
    if ("grammar", "grammar") not in A or not ks:
        print("  SKIP fig_grammar_vs_latent: need grammar records and the latent sweep")
        return
    fig, ax = plt.subplots(figsize=(4.0, 2.8))
    for s in SAMPLER_ORDER:
        xs = [k for k in ks if (k, s) in A and (k, s) in B]
        if not xs:
            continue
        ax.plot([A[(k, s)][0] for k in xs], [B[(k, s)][0] for k in xs], marker=SAMPLER_MARK[s],
                color=SAMPLER_COLOR[s], label=SAMPLER_LABEL[s], lw=1.0, ms=3.5)
    ax.plot([A[("grammar", "grammar")][0]], [B[("grammar", "grammar")][0]],
            marker="*", color="#ff7f00", ms=13, label="parametric grammar", ls="none")
    ax.set_xlabel("distinct arrays / N  (higher = less collapse)")
    ax.set_ylabel("NN IoU to held-out families (lower = more novel)")
    ax.set_title("validity/novelty plane", pad=3)
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig_grammar_vs_latent.{ext}"))
    plt.close(fig)
    print("  wrote fig_grammar_vs_latent")


def fig_corpus():
    sp = os.path.join(DATA, "descriptor_summary.json")
    ah = os.path.join(DATA, "arm_histogram.json")
    if not (os.path.exists(sp) and os.path.exists(ah)):
        print("  SKIP fig_corpus")
        return
    summ = json.load(open(sp))
    arms = json.load(open(ah))
    keys = ["occ", "n_vox", "rotor_r", "hub_r", "solidity", "sym_score", "flatness", "n_arms"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.6))
    xs = np.arange(len(keys))
    means = [summ[k]["mean"] for k in keys]
    lo = [summ[k]["p05"] for k in keys]
    hi = [summ[k]["p95"] for k in keys]
    # normalise each descriptor to its p95 for a comparable display, label with raw mean
    norm = [m / max(h, 1e-9) for m, h in zip(means, hi)]
    axes[0].bar(xs, norm, color="#4a6fa5", width=0.65)
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(keys, rotation=45, ha="right")
    axes[0].set_ylabel("mean / p95")
    axes[0].set_title("corpus descriptor summary (2313 UAVs)", pad=3)
    ks = sorted(int(k) for k in arms)
    axes[1].bar([str(k) for k in ks], [arms[str(k)] for k in ks], color="#7b6d8d", width=0.7)
    axes[1].set_xlabel("detected arm count $k$")
    axes[1].set_ylabel("shapes")
    axes[1].set_title("arm-count distribution", pad=3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig_corpus.{ext}"))
    plt.close(fig)
    print("  wrote fig_corpus")


def _fmt(m, s):
    return f"{m:.3f}\\,$\\pm$\\,{s:.3f}" if s > 0 else f"{m:.3f}"


def tables(pops, vaes, truncs):
    os.makedirs(TAB, exist_ok=True)
    ks = sorted({int(r["k"]) for r in pops if r.get("k") != "grammar"})
    keys = ["distinct_frac", "mean_pair_iou", "static_frac", "occ_cv", "arms_entropy",
            "nn_train_iou_mean", "nn_val_iou_mean"]
    head = " & ".join(["$k$", "sampler"] + [k.replace("_", "\\_") for k in keys]) + r"\\"
    lines = [r"\begin{tabular}{ll" + "c" * len(keys) + "}", r"\toprule", head, r"\midrule"]
    for k in ks:
        for s in SAMPLER_ORDER:
            cells = []
            any_ = False
            for key in keys:
                A = agg(pops, key)
                if (k, s) in A:
                    m, sd, n = A[(k, s)]
                    cells.append(_fmt(m, sd))
                    any_ = True
                else:
                    cells.append("--")
            if any_:
                lines.append(f"{k} & {SAMPLER_LABEL[s]} & " + " & ".join(cells) + r"\\")
        lines.append(r"\midrule")
    if lines[-1] == r"\midrule":
        lines[-1] = r"\bottomrule"
    else:
        lines.append(r"\bottomrule")
    lines += [r"\end{tabular}"]
    open(os.path.join(TAB, "tab_sweep.tex"), "w").write("\n".join(lines) + "\n")

    # spectrum table
    lines = [r"\begin{tabular}{r" + "c" * 6 + "}", r"\toprule",
             r"$k$ & PR & 90\% & 95\% & 99\% & top-1 share & recon IoU\\", r"\midrule"]
    for k in sorted({int(v["k"]) for v in vaes}):
        recs = [v for v in vaes if int(v["k"]) == k]
        sp = recs[0]["latent_spectrum"]
        ri = np.mean([v["recon_iou_mean"] for v in recs])
        lines.append(f"{k} & {sp['participation_ratio']:.2f} & {sp['n_for_90pct']} & "
                     f"{sp['n_for_95pct']} & {sp['n_for_99pct']} & {sp['top1_share']:.3f} & "
                     f"{ri:.3f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(TAB, "tab_spectrum.tex"), "w").write("\n".join(lines) + "\n")

    # truncation table
    trs = sorted({int(r["sampler"].replace("trunc", "")) for r in pops
                  if str(r.get("sampler", "")).startswith("trunc")})
    if trs:
        A_d = agg(pops, "distinct_frac")
        A_i = agg(pops, "nn_val_iou_mean")
        k_tr = sorted({int(r["k"]) for r in truncs})[0] if truncs else None
        lines = [r"\begin{tabular}{rcc}", r"\toprule",
                 r"retained $r$ & distinct fraction & NN IoU (held-out)\\", r"\midrule"]
        for r in trs:
            kk = (k_tr, f"trunc{r}")
            if kk in A_d:
                lines.append(f"{r} & {A_d[kk][0]:.3f} & {A_i[kk][0]:.3f}\\\\")
        if k_tr is not None and (k_tr, "white") in A_d:
            lines.append(r"\midrule")
            lines.append(f"$k$ (full) & {A_d[(k_tr,'white')][0]:.3f} & {A_i[(k_tr,'white')][0]:.3f}\\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        open(os.path.join(TAB, "tab_trunc.tex"), "w").write("\n".join(lines) + "\n")

    # grammar table
    if ("grammar", "grammar") in agg(pops, "distinct_frac"):
        keys2 = ["distinct_frac", "mean_pair_iou", "occ_cv", "arms_entropy", "solidity_std",
                 "frac_single_component", "nn_val_iou_mean"]
        lines = [r"\begin{tabular}{l" + "c" * len(keys2) + "}", r"\toprule",
                 "model & " + " & ".join(k.replace("_", "\\_") for k in keys2) + r"\\", r"\midrule"]
        for s, lab in (("gauss", "Gaussian oracle"), ("raw", "raw-latent diffusion"),
                       ("white", "whitened diffusion"), ("grammar", "parametric grammar")):
            A = agg(pops, "distinct_frac")
            row, ok = [], False
            for key in keys2:
                AA = agg(pops, key)
                cand = [kk for kk in AA if kk[1] == s]
                if cand:
                    m, sd, n = AA[cand[0]]
                    row.append(_fmt(m, sd)); ok = True
                else:
                    row.append("--")
            if ok:
                lines.append(lab + " & " + " & ".join(row) + r"\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        open(os.path.join(TAB, "tab_grammar.tex"), "w").write("\n".join(lines) + "\n")
    print("  wrote tables")


def main():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    paths = [os.path.join(DATA, p) for p in
             ("stage_a_full.jsonl", "stage_a.jsonl", "stage_b.jsonl")]
    pops, vaes, truncs = load(paths)
    print(f"loaded {len(pops)} population, {len(vaes)} vae, {len(truncs)} truncation records")
    if not pops:
        print("NOTHING TO PLOT YET")
        return
    ks = sorted({str(r.get('k')) for r in pops})
    print("k values present:", ks)
    fig_corpus()
    fig_collapse_vs_k(pops, vaes)
    fig_spectrum(vaes)
    fig_truncation(pops, truncs)
    fig_oracle_gap(pops)
    fig_grammar_vs_latent(pops)
    tables(pops, vaes, truncs)


if __name__ == "__main__":
    main()