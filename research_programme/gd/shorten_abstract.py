"""Replace the 755-word abstract with a submission-length one.

The abstract was built up over many corrections and reached 5211 characters in a single
paragraph. That is a format defect independent of the science: arXiv's abstract field caps at
1920 characters, and most venues cap at 250 words, so the paper as it stood could not be
submitted without cutting it at the submission form.

Measured first (tmp_abstract_deps.py): **zero** of the 124 pinned values live only in the
abstract, so every number removed here is still stated and verified in the body. That is why
this is safe to do late.

The replacement keeps each load-bearing claim and drops the explanatory scaffolding, which the
introduction already carries. Idempotent: a second run is a no-op.
"""
from __future__ import annotations

import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
TEX = os.path.join(PROG, "manuscript", "main.tex")

BEGIN = "\\begin{abstract}"
END = "\\end{abstract}"

# Marks the short version so a re-run replaces rather than duplicates.
SHORT_MARK = "\\noindent Generative models of three-dimensional engineering geometry are judged"

NEW = r"""\noindent Generative models of three-dimensional engineering geometry are judged by per-voxel accuracy, intersection-over-union and distributional realism. We show that the members of this battery which factor through the confusion-matrix counts cannot detect the failure mode voxel generators actually exhibit---the destruction of \emph{topological integrity}---and we prove it rather than assert it (Proposition~\ref{prop:arrangement}). On 2{,}313 voxelised multirotor airframes in which \emph{every} held-out shape is a single connected component, a variational autoencoder asked to \emph{reconstruct} its own held-out inputs emits single-component geometry only 34--90\% of the time, depending on latent width. A Gaussian oracle fitted to the aggregate posterior reaches $0.570 \pm 0.067$ over 432 re-draws across eighteen (width, training-seed) configurations, against a corpus reference of $1.000$; better training lifts \emph{reconstruction} connectivity to $0.83$ without moving the oracle, and refining to $48^3$ lowers the oracle to $0.345$. The failure therefore sits in the latent/decoder representation, not the learned score model. A \emph{one-voxel} slit reduces the single-component fraction from $1.000$ to $0.000$ while per-voxel accuracy stays $0.99960$. Two further results constrain interpretation: the historical collapse claim does not reproduce at this scale, and largest-component projection repairs connectivity to $0.96$--$1.00$ yet retains only $71\%$ of voxels for the raw sampler at the largest width. Connectivity alone also accepts a constant emitter, so we give our joint gate as necessary rather than sufficient. Finally, we audit two validity gates: the shipped geometric screen accepts only $36.3\%$ of held-out real aircraft and reduces to one check once calibrated, and the external-CFD comparison cannot be scored because its reference is not grid-converged. Both fail as \emph{instruments}, not as verdicts."""


def plain(text: str) -> str:
    """Strip LaTeX so the length measured is the length a submission form would count.

    arXiv's 1920-character limit applies to the abstract TEXT, not to its source. Counting
    len(NEW) charges the abstract for every \\emph{}, {,} and $, which no reader sees; the
    first version of this check did exactly that and failed at 2262 and 1947 characters for
    abstracts whose rendered length was well inside the limit.
    """
    s = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?\{([^{}]*)\}", r"\2", text)  # \emph{x} -> x
    s = s.replace("{,}", ",").replace("\\%", "%").replace("---", "-").replace("--", "-")
    s = re.sub(r"[${}]", "", s)
    s = s.replace("~", " ")
    return " ".join(s.split())


def main() -> int:
    tex = open(TEX, encoding="utf-8").read()
    i, j = tex.find(BEGIN), tex.find(END)
    assert i >= 0 and j > i, "abstract environment not found"
    old = tex[i + len(BEGIN):j]

    if SHORT_MARK in old and len(old.split()) < 400:
        print("abstract already shortened (%d words); nothing to do" % len(old.split()))
        return 0

    new = "\n" + NEW + "\n"
    out = tex[:i + len(BEGIN)] + new + tex[j:]

    # Post-conditions: the abstract must keep its shape and must not lose a pinned number
    # that the body does not also state. The last one is the reason this rewrite is safe --
    # tmp_abstract_deps.py measured that no pin lives only here.
    assert out.count(BEGIN) == 1 and out.count(END) == 1
    assert SHORT_MARK in out
    assert "prop:arrangement" in out, "the proposition reference was dropped"
    words = len(NEW.split())
    n_chars = len(plain(NEW))
    assert words < 420, "the short abstract is not short: %d words" % words
    assert n_chars < 1920, ("abstract renders to %d chars, over arXiv's 1920 limit"
                            % n_chars)

    open(TEX, "w", encoding="utf-8", newline="\n").write(out)
    before = len(" ".join(old.split()).split())
    print("abstract shortened: %d -> %d words, %d rendered chars (limit 1920), "
          "file %d -> %d bytes"
          % (before, words, n_chars, len(tex), len(out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
