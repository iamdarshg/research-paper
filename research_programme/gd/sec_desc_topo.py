"""Build the topology-aware-descriptor paragraph, CORRECTED after REVIEWER FINDING F3.

F3 was right, and the correction reverses the section's conclusion. The old text offered the
"moves in 100% of removal cases" rate as evidence that the suite works. But projection maps a
multi-component volume to a single-component one, and eight of the nine descriptors are constant
on single-component volumes, so a response rate of exactly 1.000 cannot be anything else. A
one-line `n_comp > 1` detector scores identically. `gd/desc_topo_tautology.py` measures this and
records it in `data/desc_topo_tautology.json`: 8 of 9 names are pinned, the one-line detector
gives 0.0000 / 1.0000, and the 0.96 severity correlation is reproduced at 0.9518 by pure
arithmetic on two-component mass fractions with no geometry at all.

What survives is narrower and still worth reporting: the shipped suite is identical in 100% of
samples in BOTH cells of the partition, so the defect it was built to have is real; and the honest
statement about the replacement is that it detects fragmentation, that this detection is
arithmetically guaranteed rather than earned, and that no descriptor in either suite measures the
magnitude of the damage or the plausibility of what survives.

Idempotent: replaces its own block if present.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
MANUSCRIPT = os.path.join(ROOT, "manuscript", "main.tex")

ANCHOR = r"\subsection{The historical collapse narrative does not reproduce}"
MARKER = r"\paragraph{The blindness is fixable, but the fix is a detector, not a measurement.}"
# Superseded headings, removed on sight so a re-run after a claim is retracted cannot leave the
# retracted text in place beside the correction.
STALE = [
    r"\paragraph{The blindness is fixable, and the fix is measurable.}",
]


def load() -> tuple[dict, dict]:
    with open(os.path.join(DATA, "desc_topo.json"), encoding="utf-8") as f:
        d = json.load(f)
    with open(os.path.join(DATA, "desc_topo_tautology.json"), encoding="utf-8") as f:
        t = json.load(f)
    return d, t


def build_paragraph(d: dict, t: dict) -> str:
    p = d["pooled"]
    n_id = p["n_projection_is_identity"]
    n_rm = p["n_projection_removed_something"]
    total = n_id + n_rm
    pinned = t["n_names_pinned_by_projection"]
    n_names = t["n_names_total"]
    rates = t["one_line_detector_rates"]
    corr_arith = t["severity_correlation_from_pure_arithmetic"]
    corr_obs = p["corr_deleted_mass_vs_shift"]["corr_deleted_vs_entropy"]
    nondef = t["non_definitional_descriptors"]
    only = ", ".join(sorted(nondef)) if nondef else "none"

    return "\n".join([
        MARKER,
        "",
        "A negative result about an instrument is only half an answer, so we also built the",
        "instrument that is not blind and report what it is actually worth. The replacement",
        "measures the components themselves before any reduction: component count, the largest",
        "component's share of the object, the number and total mass of pieces below a $2\\%$",
        "floor, the entropy of the component-size distribution, and the bounding-box fill of",
        "each substantial label.",
        "",
        "We first reported this suite as working because it moves on $100\\%$ of the samples",
        "where projection removed something and on $0\\%$ where it did not. A reviewer pointed",
        "out that this cannot be evidence, and the reviewer is right: projection maps a",
        f"multi-component volume to a single-component one, and ${pinned}$ of the ${n_names}$",
        "descriptors are constant on single-component volumes, so the response rate is fixed at",
        f"$1$ by construction. We checked rather than conceded: a one-line detector",
        f"$\\mathbf{{1}}[c(x) > 1]$ scores exactly the same two rates "
        f"(${rates['moved_when_identity']:.4f}$ and ${rates['moved_when_removed']:.4f}$) on the",
        f"same ${total}$ samples, and the only descriptor not pinned by projection is",
        f"\\texttt{{{only.replace('_', chr(92) + '_')}}}, which moves on a bare "
        f"${list(nondef.values())[0]['frac_moved_on_removal']:.2f}$",
        "of removals." if nondef else f"and no descriptor is left unpinned.",
        "The response rate is therefore arithmetic, and we withdraw it as evidence.",
        "",
        f"What survives is narrower and cleaner. The shipped suite is identical in $100\\%$ of",
        f"all ${total}$ samples, on both sides of the partition, which is the defect it was",
        "built to have; the replacement is not identical, and its partition is real rather than",
        "a tie. But the sensitivity claim goes the same way as the first. We had reported that",
        f"the entropy shift tracks the deleted mass at ${corr_obs:.2f}$ and offered that as a",
        "severity score. For a volume with two components of mass fraction $p$ and $1-p$, the",
        "deleted fraction is $\\min(p,1-p)$ and the entropy shift is",
        "$H(\\min(p,1-p))$; both are increasing functions of the same scalar, so their",
        f"correlation is a property of two functional forms. Evaluating the arithmetic alone,",
        f"with no geometry and no corpus, gives ${corr_arith:.4f}$---which is the reported",
        "value. The correlation is not a measurement of agreement between damage and",
        "descriptor, it is a fact about $p \\mapsto (p, H(p))$.",
        "",
        "So the honest summary of this subsection is a negative one, and it is the third time in",
        "this paper that a statistic looked like a result until it was traced to its algebra: the",
        "shipped battery is blind by construction; the obvious replacement detects fragmentation",
        "for the same reason a component count does, which is to say trivially; and neither",
        "suite measures how much was destroyed or whether what survived is plausible. A gate can",
        "use component count---that is legitimate, because the question ``is this one body'' has a",
        "one-line answer and we are not claiming more---but no descriptor in either suite can be",
        "reported as a topological \\emph{quality} score. We would have overstated this section",
        "had we reported the separation and omitted the arithmetic.",
        "",
        "One limit is worth stating for a practitioner. Detecting fragmentation needs no",
        "descriptor suite at all: run a connected-component labelling and threshold the count.",
        "The value of a topologically-aware suite would lie in a graded measure of what was lost,",
        "and on this evidence we do not have one.",
        "",
    ])


def main() -> int:
    d, t = load()
    with open(MANUSCRIPT, encoding="utf-8") as f:
        s = f.read()
    if ANCHOR not in s:
        print(f"anchor not found: {ANCHOR}")
        return 1

    block = build_paragraph(d, t).rstrip("\n") + "\n\n"

    if MARKER in s:
        i = s.index(MARKER)
        j = s.index(ANCHOR, i)
        s = s[:i] + block + s[j:]
        action = "replaced"
    elif any(t in s for t in STALE):
        stale = next(t for t in STALE if t in s)
        i = s.index(stale)
        j = s.index(ANCHOR, i)
        s = s[:i] + block + s[j:]
        action = "replaced (stale)"
    else:
        i = s.index(ANCHOR)
        s = s[:i] + block + s[i:]
        action = "inserted"

    if not s.rstrip().endswith("\\end{document}"):
        raise SystemExit("refusing to write: document no longer ends with \\end{document}")
    with open(MANUSCRIPT, "w", encoding="utf-8", newline="") as f:
        f.write(s)
    n = s.count(MARKER)
    print(f"{action} desc_topo paragraph; markers now {n}")
    return 0 if n == 1 else 1


if __name__ == "__main__":
    sys.exit(main())