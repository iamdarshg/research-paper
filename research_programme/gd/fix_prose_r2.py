"""Apply the remaining reviewer-2 prose corrections (F5, F6, F7, F12, F13, F14, F15, F17, F19, style).

Every edit is anchored on a substring occurring exactly once; the script asserts that and refuses
to write if the document stops ending in \\end{document}. Numbers are recomputed from the
artefacts where possible so the prose cannot drift from the record again.

Run: python gd/fix_prose_r2.py [--dry]
"""
from __future__ import annotations

import json
import os
import sys

from scipy import stats
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
TEX = os.path.join(ROOT, "manuscript", "main.tex")


def cluster_stats(path: str) -> dict:
    o = json.load(open(os.path.join(DATA, path), encoding="utf-8"))
    means = np.array([r["A_posterior"]["mean"] for r in o["rows"]])
    n = len(means)
    sd = float(means.std(ddof=1))
    t = float(stats.t.ppf(0.975, n - 1))
    half = t * sd / np.sqrt(n)
    grand = float(o["pooled_A"]["mean"])
    within = float(np.mean([r["A_posterior"]["sd"] for r in o["rows"]]))
    # REVIEWER 3 N5: the ad hoc estimator that used to sit here is NOT the intraclass
    # correlation, and printing it under that name was wrong. It was
    #     icc = max(0, sd^2 - within^2) / sd^2            -> 0.618
    # which is a variance-ratio heuristic with no name. ICC(1) is the one-way ANOVA ratio
    #     (MSB - MSW) / (MSB + (m-1) MSW) = sigma_b^2 / (sigma_b^2 + sigma_w^2),
    # where sigma_w^2 is the pooled WITHIN-cluster variance (RMS of the cluster sds, not their
    # mean -- averaging sds understates the pooled variance) and sigma_b^2 = sd^2 - sigma_w^2/m
    # with `sd` the between-cluster sd of the means and m the cluster size. That gives 0.7206,
    # which is what reviewer 3 got by running the ANOVA directly on the 18 x 24 table.
    within_rms = float(np.sqrt(np.mean([r["A_posterior"]["sd"] ** 2 for r in o["rows"]])))
    m = float(o["pooled_A"]["n"]) / n if n else 1.0
    icc = 0.0
    if sd > 0 and m > 0:
        var_b = sd ** 2 - (within_rms ** 2) / m
        icc = max(0.0, min(1.0, var_b / (var_b + within_rms ** 2))) if var_b > 0 else 0.0
    return {"n": n, "grand": grand, "sd": sd, "lo": grand - half, "hi": grand + half,
            "within": within, "icc": icc, "pooled_n": int(o["pooled_A"]["n"]),
            "max_draw": float(o["pooled_A"]["max"])}


def edits(c32: dict, c48: dict) -> list[tuple]:
    return [
        # F13 / F5: worst and best were inverted, and 0.728 was a single cluster, not a width.
        ("The worst single configuration reaches $0.904$; the best reaches $0.337$. That spread is", [
            r"At cluster level the lowest configuration is $0.337$ ($k=4$, training seed $0$) and the",
            r"highest $0.904$ ($k=2$, seed $2$). That spread is",
        ]),
        ("($0.728$), and it is achieved at the smallest width where reconstruction is weakest. This is", [
            r"($0.611$), and it is achieved at the smallest width where reconstruction is weakest.",
            r"Across the eighteen clusters the worst reconstruction value is $0.337$ and the best",
            r"$0.904$, so the largest oracle value sits above the worst cluster and below the best:",
            r"the two distributions overlap at the level of individual runs even though their means",
            r"do not. What does not overlap is the comparison that matters for the claim, which is",
            r"between the oracle's mean over configurations and the corpus. This is",
        ]),

        # F6: 0.570 +/- 0.077 is a between-configuration spread, not a standard error.
        ("The result is that the oracle is a $\\text{mean} \\pm \\text{sd}$ of $0.570 \\pm 0.077$ pooled", [
            r"The result is that the oracle's configuration means have a mean of "
            f"${c32['grand']:.3f}$ and a standard deviation of ${c32['sd']:.3f}$ across the "
            f"${c32['n']}$ (width, seed) configurations.",
            r"That second number is a \emph{between-configuration spread}, not a standard error, and",
            r"the distinction matters because the paper treats (width, seed) as the independent unit.",
            f"With ${c32['n']}$ clusters the cluster-level $95\\%$ interval for the oracle's mean is",
            f"$[{c32['lo']:.3f}, {c32['hi']:.3f}]$ (Student $t$, ${c32['n']}-1$ degrees of freedom),",
            f"against a naive interval of $[{c32['grand'] - 1.96 * c32['sd'] / np.sqrt(c32['pooled_n']):.3f},"
            f" {c32['grand'] + 1.96 * c32['sd'] / np.sqrt(c32['pooled_n']):.3f}]$ that would treat all "
            f"${c32['pooled_n']}$ draws as independent. The within-configuration sd is "
            f"${c32['within']:.3f}$, the intraclass correlation is ${c32['icc']:.2f}$, and the "
            "design-effect sample size is about $24$, not "
            f"${c32['pooled_n']}$. We quote the cluster interval wherever we quote a precision.",
            r"With per-configuration means spanning $0.481$ to $0.747$",
        ]),

        # F7: five rank correlations at n=6 with no multiplicity statement.
        ("decline from $0.626$ at $k=2$ to $0.515$ at $k=64$ ($\\rho = -0.83$, $p=0.042$). Reconstruction", [
            r"decline monotonically across the six widths of the re-draw experiment",
            r"(\texttt{data/oracle\_ci.json} width means $0.626, 0.621, 0.579, 0.543, 0.539, 0.515$;",
            r"Spearman $\rho = -1.000$ on those six points). On the independent three-seed census the",
            r"same column gives $\rho = -0.83$ with $p = 0.042$ and endpoints $0.617$ to $0.547$",
            r"(\texttt{data/connectivity\_all3.json}). We report five rank correlations against $\log_2 k$",
            r"in this paper, each on six points, so we state the multiplicity explicitly: at a",
            r"Bonferroni-corrected level of $0.01$ the oracle's $\rho = -0.83$ does \emph{not} survive",
            r"($p = 0.042$), while raw and whitened both give $\rho = -0.94$ at $p = 0.005$, which do.",
            r"We therefore treat the oracle's monotonicity as suggestive rather than established and",
            r"rely on the level comparison, which does not depend on a rank test. Reconstruction",
        ]),

        # F15: 11/11 move, not "ten of the eleven".
        ("structural identity, not a statistical one. With it removed, ten of the eleven move: rotor radius", [
            r"structural identity, not a statistical one. With it removed all eleven move: rotor radius",
        ]),

        # F17: one sentence mixed three aggregations. State each measurement's basis.
        # Spans four source lines, so it carries an explicit consume count.
        ("0.358 single-component at $48^3$ against 0.559 at $32^3$, and over its full", 4, [
            r"0.358 single-component at $48^3$ against 0.559 at $32^3$, where those two are",
            r"single-draw pooled means over the $12$ and $18$ configurations respectively and the",
            r"$48^3$ value carries a configuration sd of $0.071$. Over the full re-draw distribution,",
            r"which is a different and better-supported statistic, the oracle reaches",
            r"$0.345 \pm 0.069$ at $48^3$ against $0.570 \pm 0.077$ at $32^3$; those pairs are the",
            r"grand means and cluster spreads of the $144$- and $432$-draw experiments. The largest",
            r"configuration mean anywhere in the $48^3$ grid is 0.510, and the largest single draw",
            r"0.562; both are below the corresponding $32^3$ values",
            r"(0.747 and 0.805) and far below $1.000$. The learned samplers fall further still:",
        ]),

        # F19: the Discussion still quoted the retracted 1--2% volume cost.
        # NOTE the single backslash: `\\%` in a raw string is a LaTeX line break followed by a
        # comment, which silently deleted the rest of each line from the built PDF. Reviewer 3
        # caught this as N1. These are raw strings, so what is written is what lands in the .tex.
        ("achieves the same guarantee at $1$--$2\\%$ volume cost. The interesting question is therefore", [
            r"achieves the same guarantee at a volume cost that ranges from under $1\%$ for a",
            r"well-scaled latent to $29\%$ in the worst cell (Section~\ref{sec:results:repair}). The",
            r"interesting question is therefore",
        ]),

        # Style: the mechanism section used first-person singular; the paper uses "we" throughout.
        ("\\paragraph{I wrote down the loss's own minimiser, and it is not what I expected.}", [
            r"\paragraph{The loss's own minimiser is not the one the argument predicted.}",
        ]),
        ("for a symmetric loss is $p_i > \\tfrac12$. I predicted that volume would be", [
            r"for a symmetric loss is $p_i > \tfrac12$. The natural prediction is that this marginal",
            r"volume would be",
        ]),
        ("The two endpoints are both extremes, so I interpolate between them. Sampling a", [
            r"The two endpoints are both extremes, so the informative measurement interpolates between",
            r"them. Sampling a",
        ]),
    ]


def main() -> int:
    dry = "--dry" in sys.argv
    c32 = cluster_stats("oracle_ci.json")
    c48 = cluster_stats("oracle_ci_48.json")
    with open(TEX, encoding="utf-8") as f:
        src = f.read()
    lines = src.replace("\r\n", "\n").split("\n")

    for e in edits(c32, c48):
        if len(e) == 2:
            anchor, new = e
            consume = 1
        else:
            anchor, consume, new = e
        hits = [i for i, l in enumerate(lines) if anchor in l]
        if len(hits) != 1:
            raise SystemExit(f"anchor matched {len(hits)} lines: {anchor[:70]!r}")
        i = hits[0]
        lines[i:i + consume] = new
        print(f"  ok  {anchor[:58]!r} -> {len(new)} line(s), consumed {consume}")

    out = "\n".join(lines)
    if not out.rstrip().endswith("\\end{document}"):
        raise SystemExit("refusing to write: document no longer ends with \\end{document}")
    if "\r\n" in src:
        out = out.replace("\n", "\r\n")
    if dry:
        print("dry run; nothing written")
        return 0
    with open(TEX, "w", encoding="utf-8", newline="") as f:
        f.write(out)
    print(f"wrote {TEX} ({len(out)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())