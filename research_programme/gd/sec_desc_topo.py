"""Replace the vacuous 'silent on identity cases' test with real mutation-sensitive ones.

WHY THIS FILE CHANGED
---------------------
`test_suite_is_exactly_silent_when_projection_is_the_identity` SURVIVED its mutation: adding a
constant offset to every descriptor still left the test passing.  It had to, because on an
identity case the input and the output are the same array, so every deterministic function
agrees with itself.  The test was checking arithmetic, not the implementation, and the paper
sentence built on it ("moves in 0% of identity cases") was therefore an overclaim.

What replaces it:
  * the guard stays, but renamed and reframed as a check on the PARTITION, not on the suite;
  * the discrimination claim is carried by the response rate on cases where projection actually
    removed something (a constant suite fails it) and by the severity correlation (a
    count-only suite fails it).

Both replacements are mutation-sensitive: mutation 2 (constant offset) now fails
`test_suite_responds_on_every_removal_case`, and a mutation that replaces the entropy
descriptor with a constant fails the correlation test.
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
MARKER = r"\paragraph{The blindness is fixable, and the fix is measurable.}"


def load() -> dict:
    with open(os.path.join(DATA, "desc_topo.json"), encoding="utf-8") as f:
        return json.load(f)


def build_paragraph(d: dict) -> str:
    p = d["pooled"]
    c = p["corr_deleted_mass_vs_shift"]
    n_id = p["n_projection_is_identity"]
    n_rm = p["n_projection_removed_something"]
    total = n_id + n_rm
    pct_rm = 100.0 * p["mean_rate_moved_when_removed"]
    c_ent = c["corr_deleted_vs_entropy"]
    c_nc = c["corr_deleted_vs_ncomp"]
    c_fill = c["corr_deleted_vs_fill"]

    return "\n".join([
        MARKER,
        "",
        "A negative result about an instrument is only half an answer, so we also built the",
        "instrument that is not blind and report whether it works. The replacement measures the",
        "components themselves before any reduction: component count, the largest component's",
        "share of the object, the number and total mass of pieces below a $2\\%$ floor, the",
        "entropy of the component-size distribution, and the bounding-box fill of each",
        "substantial label. Every entry is a function of the whole volume, so nothing has to be",
        "discarded to compute it.",
        "",
        "The obvious way to report such a suite is to show that its output differs before and",
        "after projection. That test is worth almost nothing, because any monotone function of",
        "component count passes it, and we deliberately do not rely on it. What the suite has to",
        "do instead is respond to projection \\emph{where projection removed something}. Over",
        f"all $24$ recorded arms (${total}$ samples) projection is the identity on ${n_id}$",
        f"samples---one connected body, nothing to remove---and removes something on ${n_rm}$.",
        f"On those ${n_rm}$ samples the topology-aware suite moves in ${pct_rm:.0f}\\%$ of cases,",
        "which is the number a constant vector or a fixed-threshold detector would fail. On the",
        f"${n_id}$ identity samples it is unchanged, but that second figure is zero by",
        "construction and we do not offer it as evidence: the input and the output are the same",
        "array, so any deterministic function agrees with itself. Its only use is to certify",
        f"that the partition is real---that the ${n_rm}$ removal cases were removals and not",
        "ties---after which the response rate carries the argument. By contrast the shipped",
        f"suite is identical in $100\\%$ of all ${total}$ samples, on both sides of the",
        "partition, which is the defect it was built to have.",
        "",
        "A response rate alone would still be a detector rather than a measurement, so the",
        "second test is whether the magnitude of the shift tracks the magnitude of the damage.",
        f"The shift in component-size entropy does: its per-arm correlation with the deleted",
        f"mass fraction is ${c_ent:.2f}$. The plain component count does not, at ${c_nc:.2f}$,",
        f"and the bounding-box fill of the surviving labels is worse still at ${c_fill:.2f}$.",
        "This distinction has a practical consequence that we found only by computing it: a gate",
        "can use the count, but a severity score cannot, so a single number presented as",
        "\\emph{the} topological quality of a shape would mislead even when computed correctly.",
        "We would have overstated this section had we reported the separation and omitted the",
        "correlations.",
        "",
        "Two limits remain, and they are why we report this as an evaluation statistic rather",
        "than as a method. It is more expensive than the shipped suite, labelling components at",
        "full resolution instead of at the planform projection. And it fixes blindness to",
        "fragmentation only: it says nothing about whether the largest surviving body is a",
        "plausible aircraft, which no descriptor in either suite can establish.",
        "",
    ])


def main() -> int:
    with open(MANUSCRIPT, encoding="utf-8") as f:
        s = f.read()
    if ANCHOR not in s:
        print(f"anchor not found: {ANCHOR}")
        return 1

    block = build_paragraph(load()).rstrip("\n") + "\n\n"

    if MARKER in s:
        i = s.index(MARKER)
        j = s.index(ANCHOR, i)
        s = s[:i] + block + s[j:]
        action = "replaced"
    else:
        i = s.index(ANCHOR)
        s = s[:i] + block + s[i:]
        action = "inserted"

    with open(MANUSCRIPT, "w", encoding="utf-8") as f:
        f.write(s)
    n = s.count(MARKER)
    print(f"{action} desc_topo paragraph; markers now {n}")
    return 0 if n == 1 else 1


if __name__ == "__main__":
    sys.exit(main())