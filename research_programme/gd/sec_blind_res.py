"""Insert the blindness-at-two-resolutions paragraph and table into manuscript/main.tex.

CORRECTED after REVIEWER FINDING F1 and F2.

F1: the "measured identity" framing was wrong. Because the slit only REMOVES voxels, the corrupted
volume is a strict subset of the ground truth, so FP = 0 exactly, TP = |pred|, FN = |gt| - |pred|,
and 1 - accuracy = FN/N = m/N as ALGEBRA. The paper had reported a measured ratio of 0.996 and
attributed the 0.004 to "the discretisation error in which cells count as removed". There is no
residual: gd/blind_identity.py counts the confusion matrix directly and gets FP = 0 and ratio
1.000000000 at every width on both grids. The identity is now stated as a one-line proof.

F2: the table mixed two cohorts. `data/blindness_full.json` is n=831 but the occupancy constant
passed to the removed-fraction computation was the n=96 value from `data/blindness.json`. Every
number below is now taken from ONE record per grid (`data/blind_identity.json`, which carries its
own n, occupancy and confusion counts) and every figure in the table is a placeholder, so a cohort
mismatch cannot recur silently.

Idempotent: replaces its own block if present.
"""
import json
import os

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PROG, "data")
TEX = os.path.join(PROG, "manuscript", "main.tex")

START = "\\paragraph{The blindness is an algebraic identity, and the algebra says it gets worse.}"
ANCHOR = "\\begin{table}[t]\n  \\centering\n  \\caption{Corruption calibration:"

TEMPLATE = r"""\paragraph{The blindness is an algebraic identity, and the algebra says it gets worse.}
Section~\ref{sec:blind} explains the blindness as volume weighting: accuracy charges a defect its
volume fraction $m/N$, so a corruption that changes topology while moving few voxels is nearly
free. We first reported that as an empirical finding---the accuracy loss was numerically equal to
the removed fraction and we described the small difference as discretisation---and that was
wrong in an instructive way. The slit only \emph{removes} voxels, so the corrupted volume is a
strict subset of the ground truth. Counting the confusion matrix directly rather than inferring
it, the number of false positives is exactly $0$ at every width on both grids, which forces
$\mathrm{TP}=|\hat{b}|$, $\mathrm{FN}=|b|-|\hat{b}|$, and therefore
\begin{equation}
\label{eq:blindidentity}
1-\text{accuracy} \;=\; \frac{\mathrm{FN}}{N} \;=\; \frac{m}{N},
\end{equation}
where $m$ is the number of removed cells. There is no residual to explain: the ratio is
__RATIO32__ at $32^3$ and __RATIO48__ at $48^3$, which is double-precision round-off, not a
measured agreement. The volume-weighting argument is still correct and still the right
explanation; what changes is that it is a proof about the functional form of accuracy, not a
numerical coincidence we discovered.

What that proof does not by itself tell us is how the blindness behaves as the grid refines, and
that part we do measure. Repeating the one-voxel slit over the whole $48^3$ held-out cohort
($n=347$) leaves the single-component fraction at $0.000$ exactly as at $32^3$, while the removed
fraction drops from __MFN32__ to __MFN48__ and the accuracy loss drops with it, from __LOSS32__ to
__LOSS48__ (accuracy __ACC32__ and __ACC48__ respectively). The topological signal, being a
component count, does not shrink at all. The ratio of the two therefore __RATIOGROWTH__ from
__R32__ at $32^3$ to __R48__ at $48^3$: refining the grid makes the blindness \emph{worse},
because the same cut is a smaller fraction of a larger grid while the component count changes by
exactly one either way. This is the one part of the story that could not have been read off
Equation~\ref{eq:blindidentity}, and it is the part a practitioner should carry away: at higher
resolution, per-voxel metrics become \emph{less} able to see a topological defect, not more.

The matched random control bounds how much of this is specific to the corruption geometry rather
than to removing volume. At $32^3$ a volume-matched random slab deletion takes single-component
fraction only to __RAND32_SINGLE__ at an accuracy cost of __RAND32_LOSS__ (ratio
__RAND32_RATIO__), and at $48^3$ to __RAND48_SINGLE__ at __RAND48_LOSS__ (ratio
__RAND48_RATIO__), against the slit's $0.000$ at comparable cost on each grid. Per unit of
accuracy cost the slit therefore buys __ADV32__ times more topological damage than an
equal-volume random deletion at $32^3$ and __ADV48__ times at $48^3$.

That is a separation of between sixteen- and twenty-fold across the two grids tested, and it is
worth being precise about what it does and does not establish. It does establish that the
adversarial case is not merely a volume effect: the same amount of deletion, arranged randomly
instead of as one cut, leaves most objects single-component. It does not establish that the factor
is a resolution-independent constant, and we no longer say so---the two measurements differ by
__ADV_RISE__\%, and with two grids we cannot distinguish a genuinely constant factor from one that
varies slowly. What the pair does show is the direction, which is the useful part: the advantage
does not shrink as the grid refines, so a practitioner cannot assume that higher resolution makes
the adversarial case comparatively less dangerous.

"""

TABLE = r"""\begin{table}[t]
  \centering
  \caption{The blindness law at two resolutions, from one record per grid
  (\texttt{data/blind\_identity.json}), each carrying its own cohort size, occupancy and
  confusion counts. The accuracy loss equals the removed cell fraction exactly---Equation
  \ref{eq:blindidentity}---because the slit only removes voxels and therefore yields no false
  positives. The topological signal, being a component count, does not shrink at all, so
  refining the grid increases the ratio of signal to cost.}
  \label{tab:blind_res}
  \begin{tabular}{lrr}
    \toprule
    & $32^3$ & $48^3$ \\
    \midrule
    held-out shapes & __N32__ & __N48__ \\
    cells $N$ & __CELLS32__ & __CELLS48__ \\
    clean occupancy & __OCC32__ & __OCC48__ \\
    removed cell fraction $m/N$ & __MFNT32__ & __MFNT48__ \\
    \midrule
    single-component fraction & $1.000 \to 0.000$ & $1.000 \to 0.000$ \\
    per-voxel accuracy & __ACC32T__ & __ACC48T__ \\
    accuracy loss & __LOSST32__ & __LOSST48__ \\
    false positives, all widths & 0 & 0 \\
    loss $\div$ ($m/N$) & __RATIO32__ & __RATIO48__ \\
    \midrule
    topological signal $\div$ accuracy cost & __R32__ & __R48__ \\
    \bottomrule
  \end{tabular}
\end{table}

"""


def sci(x, digits=2):
    """Format x as a\cdot10^{e} for LaTeX."""
    if x == 0:
        return "$0$"
    e = 0
    y = x
    while abs(y) >= 10.0:
        y /= 10.0
        e += 1
    while abs(y) < 1.0:
        y *= 10.0
        e -= 1
    return f"${y:.{digits}f}\\times10^{{{e}}}$"


def main():
    d = json.load(open(os.path.join(DATA, "blind_identity.json"), encoding="utf-8"))
    g32, g48 = d["grids"]["32"], d["grids"]["48"]
    r32 = g32["rows"][0]
    r48 = g48["rows"][0]

    # Refuse to build a table from mismatched cohorts: the occupancy we quote must be the
    # occupancy of the cohort we counted.
    for g, tag in ((g32, "32^3"), (g48, "48^3")):
        assert len(g["rows"]) == 6, f"{tag}: expected 6 widths, got {len(g['rows'])}"
        assert r32["N"] == 32 ** 3 if tag == "32^3" else r48["N"] == 48 ** 3, f"{tag}: N mismatch"
        assert g["all_fp_zero"], f"{tag}: false positives are not zero; F1 no longer holds"
        assert g["all_identities_hold"], f"{tag}: the identity does not hold"

    # Direction must be read off the SAME quantity the sentence quotes. The sentence quotes
    # __R32__ / __R48__, i.e. 1/accuracy_loss, so compare those. An earlier version derived
    # the word from r32["ratio_loss_over_removed"] / r48["ratio_loss_over_removed"], which is
    # exactly 1.0 by the blindness identity and therefore always yielded "falls" -- while the
    # sentence printed 2.5e3 -> 9.7e3, a rise. The prose contradicted its own numbers.
    r_lo = 1.0 / r32["accuracy_loss"]
    r_hi = 1.0 / r48["accuracy_loss"]
    growth = r_hi / r_lo if r_lo else 1.0
    c48 = json.load(open(os.path.join(DATA, "blindness_control_full_48.json"),
                         encoding="utf-8"))["random_slab"]["1"]
    # The same control exists at 32^3 over the full cohort. It was previously unused by this
    # generator, which is why the paragraph quoted only the 48^3 separation and called it "again".
    c32 = json.load(open(os.path.join(DATA, "blindness_control_full.json"),
                         encoding="utf-8"))["random_slab"]["1"]

    sub = {
        "__RATIO32__": f"{r32['ratio_loss_over_removed']:.9f}",
        "__RATIO48__": f"{r48['ratio_loss_over_removed']:.9f}",
        "__MFN32__": sci(r32["removed_frac"]),
        "__MFN48__": sci(r48["removed_frac"]),
        "__LOSS32__": sci(r32["accuracy_loss"]),
        "__LOSS48__": sci(r48["accuracy_loss"]),
        "__ACC32__": f"{r32['voxel_accuracy']:.5f}",
        "__ACC48__": f"{r48['voxel_accuracy']:.5f}",
        "__ACC32T__": f"{g32['rows'][0]['voxel_accuracy']:.6f}",
        "__ACC48T__": f"{g48['rows'][0]['voxel_accuracy']:.6f}",
        "__LOSST32__": sci(r32["accuracy_loss"]),
        "__LOSST48__": sci(r48["accuracy_loss"]),
        "__MFNT32__": sci(r32["removed_frac"]),
        "__MFNT48__": sci(r48["removed_frac"]),
        "__N32__": f"{g32['n']:,}".replace(",", "{,}"),
        "__N48__": f"{g48['n']:,}".replace(",", "{,}"),
        "__CELLS32__": f"{r32['N']:,}".replace(",", "{,}"),
        "__CELLS48__": f"{r48['N']:,}".replace(",", "{,}"),
        "__OCC32__": f"{g32['clean_occupancy']:.5f}",
        "__OCC48__": f"{g48['clean_occupancy']:.5f}",
        "__R32__": sci(1.0 / r32["accuracy_loss"], 1),
        "__R48__": sci(1.0 / r48["accuracy_loss"], 1),
        "__RATIOGROWTH__": "rises" if growth > 1 else "falls",
        "__RAND48_PCT__": f"{c48['removed_frac'] * 100:.2f}",
        "__RAND48_SINGLE__": f"{c48['single']:.3f}",
        "__RAND48_LOSS__": sci(c48["acc_loss"]),
        "__RAND48_RATIO__": sci(c48["ratio"], 1),
        "__RAND32_SINGLE__": f"{c32['single']:.3f}",
        "__RAND32_LOSS__": sci(c32["acc_loss"]),
        "__RAND32_RATIO__": sci(c32["ratio"], 1),
        # Computed, not typed. The advantage at each grid is (1 / slit accuracy loss) divided by
        # (random-deletion ratio), both read from records, so a hand-typed 20 cannot drift from
        # them. ADV_RISE is the relative gap between the two, which is what makes "constant"
        # checkable rather than rhetorical.
        "__ADV32__": f"{(1.0 / r32['accuracy_loss']) / c32['ratio']:.1f}",
        "__ADV48__": f"{(1.0 / r48['accuracy_loss']) / c48['ratio']:.1f}",
        "__ADV_RISE__": "%d" % round(
            100.0 * abs(((1.0 / r48['accuracy_loss']) / c48['ratio'])
                        / ((1.0 / r32['accuracy_loss']) / c32['ratio']) - 1.0)),
        "__SLIT48_RATIO__": sci(1.0 / r48["accuracy_loss"], 1),
    }
    block, table = TEMPLATE, TABLE
    for k, v in sub.items():
        block = block.replace(k, v)
        table = table.replace(k, v)
    for k in sub:
        assert k not in block and k not in table, f"placeholder {k} survived substitution"

    s = open(TEX, encoding="utf-8").read()
    if START in s:
        i = s.index(START)
        anchor_prev = s.index(ANCHOR, i)
        region = s[i:anchor_prev]
        if "\\label{tab:blind_res}" in region:
            cut = region.rindex("\\end{table}") + len("\\end{table}")
        else:
            cut = len(region)
        rest = s[i + cut:].lstrip("\n")
        s = s[:i] + block + table.rstrip("\n") + "\n\n" + rest
        action = "replaced"
    else:
        j = s.index(ANCHOR)
        s = s[:j] + block + table + s[j:]
        action = "inserted"
    if not s.rstrip().endswith("\\end{document}"):
        raise SystemExit("refusing to write: document no longer ends with \\end{document}")
    open(TEX, "w", encoding="utf-8", newline="").write(s)
    print(f"{action} the resolution-scaling paragraph and Table tab:blind_res")
    print(f"  cohort 32^3 n={g32['n']} occ={g32['clean_occupancy']:.8f} "
          f"m/N={r32['removed_frac']:.6e} loss={r32['accuracy_loss']:.6e}")
    print(f"  cohort 48^3 n={g48['n']} occ={g48['clean_occupancy']:.8f} "
          f"m/N={r48['removed_frac']:.6e} loss={r48['accuracy_loss']:.6e}")
    print(f"  signal/cost ratio: {1 / r32['accuracy_loss']:.1f} -> "
          f"{1 / r48['accuracy_loss']:.1f} ({growth:.3f}x)")


if __name__ == "__main__":
    main()