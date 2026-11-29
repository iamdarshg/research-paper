"""Regenerate the mechanism subsection from data/objective_geometry.json.

Idempotent: running it twice leaves the file byte-identical.

BOUNDARY BUG, FIXED AND RECORDED.  The first version bounded its own region by searching for
the next "\\subsection" after the label, and fell back to `len(s)` when there was none.  The
mechanism subsection is the LAST subsection in Results, immediately before
"\\section{Discussion}", so the fallback fired and the script deleted the Discussion,
Limitations, Conclusion and bibliography -- 9,735 bytes of manuscript.  The number verifier
caught it on the next run, because every C15 check lives in Limitations.  The boundary is now
the next "\\section", with an explicit assertion that the document still ends with
"\\end{document}" and that the section count is unchanged; a truncating edit fails loudly
instead of quietly succeeding.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

DATA = os.path.join(HERE, "data")
TEX = os.path.join(HERE, "manuscript", "main.tex")

MARKER = r"\subsection{The deficit is a property of factorisation, not of the generator}"
LABEL = r"\label{sec:mechanism}"

TEMPLATE = r"""\subsection{The deficit is a property of factorisation, not of the generator}
\label{sec:mechanism}

Everything above measures \emph{which} samplers fail. It does not say why, and a
reader is entitled to ask whether the deficit is a shortcoming of our particular
decoder or something the representation forces. This subsection answers that with a
model-free measurement.

\paragraph{The objective cannot see the relation it is being asked to produce.}
The decoder is trained with per-voxel binary cross-entropy, which is a sum of
independent terms $f(\ell_i, y_i)$ over voxels. Its Hessian with respect to the
logits is therefore exactly diagonal: computed by autograd on the shipped loss over
@NVOX@ voxels, the largest off-diagonal entry is @OFFDIAG@ and the off-diagonal
share of total curvature is @OFFSHARE@. Every cross-partial is zero, so no pair of
voxels is coupled by the objective at any order. ``These two voxels lie in the same
connected component'' is not a function the gradient can represent. Whatever
connectivity the decoder achieves, it achieves through its receptive field, and the
loss neither rewards nor penalises it.

\paragraph{I wrote down the loss's own minimiser, and it is not what I expected.}
Because the objective is separable, its unconstrained minimum over the corpus is the
pointwise marginal $p_i = \Pr[\text{voxel } i \text{ occupied}]$, and the Bayes rule
for a symmetric loss is $p_i > \tfrac12$. I predicted that volume would be
fragmented, which would have made ``the objective prefers fragmentation'' a theorem.
It is not fragmented: thresholding the corpus marginal at $0.5$ yields
@BAYESVOX@ voxels in @BAYESNCOMP@ component, carrying @BAYESFRAC@ of a typical
object's volume. That is a weaker statement about the objective and a stronger
explanation of the capacity sweep: the loss pulls toward a \emph{connected but
collapsed} body, so added decoder capacity buys connectivity by converging on that
body, and pays for it in diversity. The pattern Section~\ref{sec:capacity} reports is
what this mechanism predicts.

A caveat, because the reasoning above is easy to over-extend. An earlier draft of
this paragraph claimed the loss is arrangement-invariant, on the grounds that it
depends only on the confusion counts. That is false, and the measurement is in the
artefact: permuting which cells are occupied while holding the count and the
prediction field fixed moves the loss by @ARRRANGE@, or @ARRRATIO@ standard
deviations. The loss \emph{is} sensitive to arrangement---through the arbitrary
pairing of each logit with each target, not through any topological preference. What
is exactly arrangement-invariant is the thresholded metric family, which is
Proposition~\ref{prop:arrangement}. The distinction matters for what this section can
claim: separability, not invariance, is the load-bearing property.

\paragraph{Sampling the corpus's own marginals with no model at all fragments completely.}
If the deficit belonged to the generative machinery, then reproducing the corpus's
per-voxel statistics by the simplest available mechanism---drawing each voxel
independently as Bernoulli$(p_i)$---should give something connected, because the
statistics being matched are the corpus's own. It does not. Over @NULLN@ such
samples the mean component count is @NULLNCOMP@ and the single-component fraction is
@NULLFRAC@. No training, no latent space, no decoder. Independent sampling from the
corpus's own marginals is already maximally fragmented.

Two controls make that comparison mean something. Real held-out shapes, measured by
the same code, are single-component in every case (@CORPUSFRAC@). And real shapes
\emph{thinned} to the marginal's own occupancy---so that the fragmented samples
cannot be dismissed as merely too small---remain single-component in @THINFRAC@ of
cases. The difference between @NULLFRAC@ and @THINFRAC@ at matched occupancy is the
joint structure that a factorised representation discards.

\paragraph{How much correlation would be enough, stated in voxels.}
The two endpoints are both extremes, so I interpolate between them. Sampling a
thresholded Gaussian random field, with the threshold set per draw to reproduce the
corpus occupancy exactly, and sweeping only the correlation length: at
$\sigma = 8$ voxels @SIG8@ of samples are connected, at $\sigma = 12$, @SIG12@;
and even at $\sigma = 16$---half the grid---only @SIG16@. Connected geometry at this
density does not require a little spatial correlation. It requires correlation
comparable to the size of the object. A representation that models voxels
conditionally on a latent code but treats the remaining conditional as a product of
independent Bernoullis has to supply, through that code, a correlation length it has
no term for.

The honest summary is that this section explains the \emph{shape} of our results and
does not solve them. It says why more capacity helps connectivity and costs
diversity, why a prior matched to the posterior inherits the decoder's fragmentation
rather than repairing it, and why a one-voxel cut is invisible to the objective that
produced the geometry. It does not say which architecture would fix it, and we have
not built one.
"""


def fnum(x, dp=3):
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, int):
        return str(x)
    return f"{x:.{dp}f}"


def main() -> int:
    d = json.load(io.open(os.path.join(DATA, "objective_geometry.json"), encoding="utf-8"))
    hess = d["S1_hessian_is_pair_diagonal"]
    arr = d["S1b_arrangement_sensitivity_of_the_loss"]
    marg = d["S3_marginal_minimiser"]
    null = d["S4_factorised_null_model"]
    lad = d["S5_correlation_ladder"]
    bayes = marg["bayes_0p5"]
    by = {r["sigma_voxels"]: r for r in lad["rows"]}

    vals = {
        "@NVOX@": f"{hess['n_voxels']:,}".replace(",", "{,}"),
        "@OFFDIAG@": ("exactly $0$" if hess["max_abs_offdiagonal"] == 0.0
                      else fnum(hess["max_abs_offdiagonal"], 6)),
        "@OFFSHARE@": ("exactly $0$" if hess["offdiagonal_share_of_total_curvature"] == 0.0
                       else fnum(hess["offdiagonal_share_of_total_curvature"], 6)),
        "@BAYESVOX@": f"{bayes['n_voxels']:,}".replace(",", "{,}"),
        "@BAYESNCOMP@": str(bayes["n_comp"]),
        "@BAYESFRAC@": fnum(bayes["share_of_typical_object"], 3),
        "@ARRRANGE@": fnum(arr["range"], 4),
        "@ARRRATIO@": fnum(arr["range_over_sd"], 2),
        "@NULLN@": str(null["n"]),
        "@NULLNCOMP@": fnum(null["independent_bernoulli"]["ncomp_mean"], 2),
        "@NULLFRAC@": fnum(null["independent_bernoulli"]["frac_single"], 4),
        "@CORPUSFRAC@": fnum(null["corpus_holdout"]["frac_single"], 4),
        "@THINFRAC@": fnum(null["thinned_corpus_control"]["frac_single"], 3),
        "@SIG8@": fnum(by[8.0]["frac_single"], 3),
        "@SIG12@": fnum(by[12.0]["frac_single"], 3),
        "@SIG16@": fnum(by[16.0]["frac_single"], 3),
    }
    text = TEMPLATE
    for k, v in vals.items():
        text = text.replace(k, v)
    leftover = sorted({t for t in text.split() if re.fullmatch(r"@[A-Z0-9]+@", t)})
    if leftover:
        raise SystemExit(f"unsubstituted placeholders: {leftover}")

    src = io.open(TEX, encoding="utf-8").read()
    crlf = "\r\n" in src
    s = src.replace("\r\n", "\n")
    n_sections_before = len(re.findall(r"^\\section\{", s, re.M))

    if LABEL in s:
        i = s.index(LABEL)
        start = s.rindex("\\subsection", 0, i)
        # The region ends at the next \section, NOT at the next \subsection: this subsection
        # is the last one in Results, so a subsection search finds nothing and the naive
        # fallback to len(s) silently deleted the rest of the paper.
        m = re.search(r"^\\section\{", s[i:], re.M)
        if m is None:
            raise SystemExit("no following \\section; refusing to guess a region boundary")
        end = i + m.start()
        s = s[:start] + text.strip("\n") + "\n\n" + s[end:]
        action = "replaced"
    else:
        anchor = "\n\\section{Discussion}"
        if anchor not in s:
            raise SystemExit("anchor \\section{Discussion} not found")
        j = s.index(anchor) + 1
        s = s[:j] + text.strip("\n") + "\n\n" + s[j:]
        action = "inserted"

    # Post-conditions. A truncating edit must fail here rather than produce a build that
    # silently omits half the paper.
    if not s.rstrip().endswith("\\end{document}"):
        raise SystemExit("refusing to write: document no longer ends with \\end{document}")
    n_sections_after = len(re.findall(r"^\\section\{", s, re.M))
    if n_sections_after != n_sections_before:
        raise SystemExit(f"refusing to write: section count {n_sections_before} -> "
                         f"{n_sections_after}")

    out = s.replace("\n", "\r\n") if crlf else s
    io.open(TEX, "w", encoding="utf-8", newline="").write(out)
    print(f"{action} the mechanism subsection; markers now {s.count(MARKER)}; "
          f"sections {n_sections_after}; sha {hashlib.sha256(out.encode()).hexdigest()[:16]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())