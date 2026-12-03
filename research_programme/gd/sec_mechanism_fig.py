"""Insert the mechanism figure float after the mechanism subsection's opening paragraph."""
from __future__ import annotations

import io
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(HERE, "manuscript", "main.tex")

SUB = r"\subsection{The deficit tracks the factorised representation, not the training procedure}"
FLOAT = r"""\begin{figure}[t]
\centering
\includegraphics[width=\linewidth]{figs/fig_mechanism.pdf}
\caption{Why a factorised representation fragments at this density, and where each
population sits. \textbf{(a)} Sampling a thresholded Gaussian random field with the
threshold chosen per draw to reproduce the corpus occupancy exactly, so correlation length
is the only quantity that varies. At $\sigma = 4$ voxels no sample is connected; the curve
is still rising at $\sigma = 16$, half the grid. \textbf{(b)} Every population we measured,
on the same axis. The generators sit nearer the factorised end ($0.000$) than the corpus
($1.000$), and real shapes thinned to the marginal's occupancy stay connected ($0.949$),
which rules out the objection that the factorised samples are merely too small.}
\label{fig:mechanism}
\end{figure}"""

MARK = r"\label{fig:mechanism}"


def main() -> int:
    src = io.open(TEX, encoding="utf-8").read()
    crlf = "\r\n" in src
    s = src.replace("\r\n", "\n")

    if MARK in s:
        print("figure float already present")
        return 0
    if SUB not in s:
        raise SystemExit("mechanism subsection not found; run sec_mechanism.py first")

    i = s.index(SUB)
    # place it after the first paragraph break following the subsection heading
    j = s.index("\n\n", i)
    s = s[:j + 2] + FLOAT + "\n\n" + s[j + 2:]

    out = s.replace("\n", "\r\n") if crlf else s
    io.open(TEX, "w", encoding="utf-8", newline="").write(out)
    print(f"inserted fig:mechanism float; count now {s.count(MARK)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())