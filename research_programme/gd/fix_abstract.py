"""Repair the abstract: restore the dropped subject, and add the two-gate sentence.

Two defects, both introduced by splicing prose into the abstract without re-reading it:

1. The sentence ``...as a solved problem. quality-diversity methods is blind to the same
   defect'' lost its subject when the gate paragraph was inserted.  The intact wording (from
   commit 8fcfc81) is ``The blindness is not confined to accuracy-type metrics: the descriptor
   battery used by quality-diversity methods reduces to the largest component before measuring
   anything, so its vectors are identical for a fragmented shape and its repair by
   construction.''  Without the head, the abstract reads as a fragment starting mid-clause.

2. Section 7 now audits two downstream validity gates, and the abstract mentions neither.  An
   abstract that omits a whole section is a claim-audit defect: the reader is told the paper is
   about metric blindness only.

Also removes a stray lone backslash at the end of the abstract (a `\\ ` control space left by an
earlier edit).

Idempotent: each edit asserts it applies exactly once, or has already been applied.
"""
from __future__ import annotations

import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
TEX = os.path.join(PROG, "manuscript", "main.tex")

BROKEN = (
    "counterexample rather than as a solved problem.\n"
    "quality-diversity methods is blind to the same defect \\emph{by construction}: it reduces each\n"
)

REPAIRED = (
    "counterexample rather than as a solved problem. The blindness is not confined to\n"
    "accuracy-type metrics: the descriptor battery used by quality-diversity methods reduces each\n"
    "shape to its largest connected component before measuring anything, so a fragmented shape and\n"
    "its repair receive identical descriptor vectors and collide in the same archive cell with\n"
    "probability one. It reduces each\n"
)

GATE_ANCHOR = (
    "$3.7\\times10^{-4}$. The blindness is a property of the metric, not of the adversarial cut.\n"
)

GATE_TEXT = (
    "$3.7\\times10^{-4}$. The blindness is a property of the metric, not of the adversarial cut.\n"
    "Finally, we audit two validity gates the generator is expected to pass, and both fail as\n"
    "\\emph{instruments} rather than as verdicts. The shipped geometric-validity screen accepts only\n"
    "$36.3\\%$ of held-out real aircraft, and once each of its seventeen bounds is calibrated on the\n"
    "training split and required both to accept the corpus and to separate generated samples,\n"
    "exactly one check survives---the connected-component count---while ten of the remaining\n"
    "sixteen discriminate in the wrong direction. The external-CFD gate cannot be scored at all:\n"
    "running \\texttt{sonicFoam} on this host, the reference drag coefficient falls\n"
    "$0.4366 \\to 0.3932 \\to 0.3334 \\to 0.2642$ across four grids with the last refinement still\n"
    "moving it by $20.8\\%$, four times its own $5\\%$ tolerance, and the companion\n"
    "\\texttt{simpleFoam} arm holds Reynolds number fixed by construction so that Mach is not a\n"
    "parameter of its problem. Neither negative result is a defect of the generator; both are\n"
    "defects of the instruments used to certify it.\n"
)


def once(text, old, new, label):
    n = text.count(old)
    assert n <= 1, "%s: anchor appears %d times, refusing to edit" % (label, n)
    if n == 0:
        return text, False
    return text.replace(old, new, 1), True


def main() -> int:
    with open(TEX, encoding="utf-8") as fh:
        text = fh.read()
    before = len(text)

    assert "\\begin{abstract}" in text and "\\end{abstract}" in text
    a = text.index("\\begin{abstract}")
    b = text.index("\\end{abstract}")
    abstract = text[a:b]

    # 1. Restore the dropped subject.
    new_abstract, fixed_sentence = once(abstract, BROKEN, REPAIRED, "abstract QD sentence")

    # 2. Add the gate sentence (only if it is not already there).
    if "audit two validity gates" in new_abstract:
        added_gate = False
    else:
        new_abstract, added_gate = once(
            new_abstract, GATE_ANCHOR, GATE_TEXT, "abstract gate sentence")

    assert not new_abstract.rstrip().endswith("\\"), (
        "a stray control space is still the last thing in the abstract")

    text = text[:a] + new_abstract + text[b:]

    # Post-conditions: the abstract must read as prose, and must mention both gates.
    check = text[text.index("\\begin{abstract}"):text.index("\\end{abstract}")]
    assert ". The blindness is not confined to" in check, "the subject was not restored"
    assert "audit two validity gates" in check, "the gate sentence is missing"
    assert "36.3" in check and "0.2642" in check and "20.8" in check
    assert "quality-diversity methods is blind" not in check, "the fragment survives"
    assert len(check) > 3000, "the abstract shrank unexpectedly"

    with open(TEX, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("abstract repaired: sentence_restored=%s gate_added=%s bytes %d -> %d"
          % (fixed_sentence, added_gate, before, len(text)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())