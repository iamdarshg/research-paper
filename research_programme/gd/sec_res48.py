"""Insert the 48^3 resolution-replication subsection into manuscript/main.tex.

Idempotent: refuses to insert twice, so `gd/build_paper.py` can call it unconditionally.
Written as a script rather than a hand edit because the paragraph carries a dozen measured
numbers that must stay in sync with data/census48.json and data/oracle_ci_48.json.
"""
import json
import os
import statistics as S

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PROG, "data")
TEX = os.path.join(PROG, "manuscript", "main.tex")
ANCHOR = "\\section{Discussion}"

TEMPLATE = r"""\subsection{The dissociation replicates, and sharpens, at $48^3$}
\label{sec:res48}

Every result so far is at $32^3$, and a single resolution is the weakest kind of generality
claim: a reader is entitled to ask whether the collapse is an artefact of a grid so coarse
that a body is a few hundred voxels. Raising the grid is the obvious test, and the corpus
makes it cheap, because the $96^3$ originals pool exactly to $48^3$. We therefore retrained
the whole ladder at $48^3$: six widths, two training seeds, twenty-five epochs, the same
decoder width and $\beta$, $128$ samples per arm per cell, and a fresh leakage-free family
split computed at this resolution (the split is a function of the grid: $852$ families here
against $743$ at $32^3$). Table~\ref{tab:res48} and Figure~\ref{fig:res48} report it.

\begin{table}[t]
  \centering
  \caption{Resolution replication. Reconstruction and the Gaussian oracle at both grids,
  against a held-out corpus that is $1.000$ single-component at both. Raising resolution
  lowers \emph{both} generators while leaving the corpus untouched, so the deficit grows
  rather than shrinks when the task gets harder. The last two columns give the two learned
  samplers at $48^3$.}
  \label{tab:res48}
  \input{tables/tab_res48.tex}
\end{table}

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figs/fig_res48.pdf}
  \caption{The dissociation at two resolutions. (a) Reconstruction and the Gaussian oracle
  side by side against held-out corpus. Both distributions fall when the grid is refined
  while the corpus stays at $1.000$. (b) The reconstruction-minus-oracle difference, which is
  the quantity the representational claim rests on. At $32^3$ it is negative at two widths; at
  $48^3$ it is negative at one, and the ordering is not stable across resolution, so we do not
  claim a consistent sign for it.}
  \label{fig:res48}
\end{figure}

The corpus survives the refinement completely: $347$ held-out shapes, all $1.000$
single-component, at occupancy $0.0178$. Block-max pooling can only merge components, never
split them, so a $1.000$ at $48^3$ is a stronger statement than the same number at $32^3$,
not a weaker one. The generators do not survive it. Pooled over widths, the oracle averages
__GAUSS48__ single-component at $48^3$ against __GAUSS32__ at $32^3$; those two are
single-draw pooled means over the $12$ and $18$ configurations respectively. Over the full
re-draw distribution, a different and better-supported statistic, the oracle reaches
__O48MEAN__ $\pm$ __O48SD__ at $48^3$ against __O32MEAN__ $\pm$ __O32SD__ at $32^3$; those
pairs are grand means with pooled spreads over $144$ and $432$ draws; each spread is the
standard deviation across all of that resolution's draws, not across configurations. The largest configuration
mean anywhere in the $48^3$ grid is __O48CELL__, and the
largest single draw __O48DRAW__; both are below the corresponding $32^3$ values
(__O32CELL__ and __O32DRAW__) and far below $1.000$. The learned samplers fall further still:
the raw arm averages __RAW48__ against __RAW32__ and the white arm __WH48__ against
__WH32__, and at the largest width the two emit single-component geometry in __RAW48K64__
and __WH48K64__ of samples.

That direction of change is the informative part. Refining the grid leaves the corpus value
exactly where it was and moves every generator down. A defect that grew with resolution would
be consistent with a discretisation artefact---too few voxels to express a connected body---and
we would have to withdraw the representational claim. The opposite happens: the finer grid
gives a connected body more room, the corpus uses it, and the generators lose ground anyway.
This is what a decoder that cannot commit to a connected global structure looks like, and it
is the same conclusion the capacity control reaches from the other direction, where more
training lifted reconstruction but not the oracle.

One result here we did not predict, and we report it as measured rather than explained:
the ordering of reconstruction against the oracle does not survive the change of grid. At
$32^3$ reconstruction is the stronger of the two at four of six widths and weaker at $k=4$ and
$k=8$; at $48^3$ it is stronger at five and weaker at $k=2$, where it reaches __REC48K2__
against the oracle's __G48K2__. The two grids' weak widths are different sets, and the
margins at the crossover widths are of the same size as the seed-to-seed spread in
reconstruction's own profile ($0.389$, $0.537$, $0.620$, $0.424$, $0.460$, $0.506$ at
$48^3$, the seed-dominated behaviour already documented at $32^3$). With two training seeds
we cannot separate a genuine reconstruction--oracle crossover from run-to-run variation, and
we do not try. What we claim is only what both grids support: neither generator approaches the
corpus value at any width, and refining the grid does not help either of them. An earlier draft
of this section asserted that reconstruction beats the oracle at every width; our own
measurement contradicts that, and we correct it here rather than quietly dropping the
sentence.

"""


def main():
    c48 = json.load(open(os.path.join(DATA, "census48.json")))
    o48 = json.load(open(os.path.join(DATA, "oracle_ci_48.json")))
    c32 = json.load(open(os.path.join(DATA, "connectivity_all3.json")))
    o32 = json.load(open(os.path.join(DATA, "oracle_ci.json")))

    g32 = []
    raw32 = []
    white32 = []
    for row in c32["rows"]:
        g32.append(row["gen"]["gauss"]["frac_single_component"])
        raw32.append(row["gen"]["raw"]["frac_single_component"])
        white32.append(row["gen"]["white"]["frac_single_component"])

    sub = {
        "__GAUSS48__": f'{c48["pooled"]["gauss"]["mean"]:.3f}',
        "__GAUSS32__": f'{S.mean(g32):.3f}',
        "__O48MEAN__": f'{o48["pooled_A"]["mean"]:.3f}',
        "__O48SD__": f'{o48["pooled_A"]["sd"]:.3f}',
        "__O32MEAN__": f'{o32["pooled_A"]["mean"]:.3f}',
        "__O32SD__": f'{o32["pooled_A"]["sd"]:.3f}',
        "__O48CELL__": f'{o48["per_cell_mean_max"]["A_max_of_cell_means"]:.3f}',
        "__O48DRAW__": f'{o48["per_cell_mean_max"]["A_max_of_any_draw"]:.3f}',
        "__O32CELL__": f'{o32["per_cell_mean_max"]["A_max_of_cell_means"]:.3f}',
        "__O32DRAW__": f'{o32["per_cell_mean_max"]["A_max_of_any_draw"]:.3f}',
        "__RAW48__": f'{c48["pooled"]["raw"]["mean"]:.3f}',
        "__RAW32__": f'{S.mean(raw32):.3f}',
        "__RAW48K64__": f'{c48["by_width"]["64"]["raw"]["frac_single_mean"]:.3f}',
        "__WH48K64__": f'{c48["by_width"]["64"]["white"]["frac_single_mean"]:.3f}',
        "__WH48__": f'{c48["pooled"]["white"]["mean"]:.3f}',
        "__WH32__": f'{S.mean(white32):.3f}',
        "__REC48K2__": f'{c48["recon_per_width"]["2"]["mean"]:.3f}',
        "__G48K2__": f'{c48["by_width"]["2"]["gauss"]["frac_single_mean"]:.3f}',
    }
    section = TEMPLATE
    for k, v in sub.items():
        section = section.replace(k, v)
    # width profile quoted in the text must match the artefact
    prof = ", ".join(f'${c48["recon_per_width"][k]["mean"]:.3f}$' for k in ("2", "4", "8", "16", "32", "64"))
    section = section.replace(
        "$0.389$, $0.537$, $0.620$, $0.424$, $0.460$, $0.506$ at $48^3$", prof + " at $48^3$"
    )

    s = open(TEX, encoding="utf-8").read()
    if "\\label{sec:res48}" in s:
        # Replace only this subsection, not everything up to \section{Discussion}.
        # The old `end = s.index(ANCHOR, start)` swallowed every section that lived
        # between this one and the Discussion - it deleted the whole out-of-sample
        # attacker section and its table on every build, and the build's own comment
        # already warned that generators must not rewrite across that range.
        start = s.index("\\subsection{The dissociation replicates")
        # end at the next sectioning command after this subsection, or the anchor
        nxt = min([k for k in (s.find("\\section{", start + 1), s.find("\\subsection{", start + 1))
                   if k > 0] or [s.index(ANCHOR, start)])
        end = min(nxt, s.index(ANCHOR, start))
        s = s[:start] + section + s[end:]
        action = "replaced"
    else:
        i = s.index(ANCHOR)
        s = s[:i] + section + s[i:]
        action = "inserted"
    open(TEX, "w", encoding="utf-8").write(s)
    print(f"{action} the 48^3 subsection in manuscript/main.tex")


if __name__ == "__main__":
    main()