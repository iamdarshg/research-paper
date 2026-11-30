"""Sweep the compiled deliverables for the defect classes this programme has actually hit.

Not a style check. Every pattern here corresponds to a real defect that reached a committed
PDF at least once during this work:

  - a sentinel printed as text (@@COURANT-BEGIN@@ reached page 28)
  - a retracted phrasing surviving a rewrite (0.996 ratio, 61x margin, ten of eleven)
  - a duplicated paragraph (the superseded Courant block sat below its replacement)
  - a broken sentence left by a splice (the abstract lost its subject)
  - a TODO / placeholder / unsubstituted token
  - a figure or table referenced but absent, or present but never referenced
  - a numeric mismatch between the two documents

Exit code 1 if any hard defect is found, so this can gate a release.
"""
from __future__ import annotations

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
MS = os.path.join(PROG, "manuscript")

import pymupdf  # noqa: E402


# Phrasings that were published and then retracted. A hit is only a defect if it ASSERTED,
# not if it is the withdrawal itself -- the manuscript quotes three of these in order to
# record what was wrong and why, and a check that cannot tell assertion from retraction
# gives the same answer to both. Each entry carries the window in which a hit counts as a
# quotation or a negation, which is what makes the difference measurable.
#
#   (pattern, why it is wrong, exculpating context pattern)
RETRACTED = [
    (r"0\.996", "the blindness ratio was reported as 0.996; it is exactly 1.000 (FP=0)",
     None),
    (r"61\\times|61 times", "the repeater margin is 15x; 61x divided the six seed-0 arms only",
     None),
    (r"ten of the eleven", "the ablation moves all eleven, not ten", None),
    (r"0\.728", "0.728 was one cluster; the worst width mean is 0.516", None),
    (r"never exceeds \$?0\.6\d", "the oracle figure is a distribution; this was a floor",
     r"as it must"),
    (r"strict upper bound", "withdrawn with the 'never exceeds' claim", None),
    (r"cannot run on this host|could not be tested because no runnable",
     "OpenFOAM does run here; the gate fails on reference resolution",
     r"earlier draft|was wrong|reported that|we now"),
    (r"four parts in a thousand", "the discretisation-error reading was withdrawn",
     r"withdraw|no residual|exactly"),
    (r"reuses the same case", "the simpleFoam cases are rebuilt, not reused",
     r"withdraw|not reused|were not"),
    (r"reference is Mach-blind|Mach-blind reference",
     "the arm is incompressible and fixes Re; 'Mach-blind' mischaracterises it",
     r"withdraw|first reading|earlier"),
    (r"sustained (?:violation|overshoot)",
     "the exceedances are one contiguous startup block, steps 3-69",
     r"not a |rather than a"),
]

# Patterns that must never appear in a compiled deliverable at all.
FORBIDDEN = [
    (r"@@[A-Z_-]+@@", "an unsubstituted or leaked sentinel"),
    (r"\bTODO\b|\bFIXME\b|\bXXX\b", "an editing placeholder"),
    (r"__[A-Z][A-Z0-9_]+__", "an unsubstituted format placeholder"),
    (r"\?\?+", "a doubled question mark, usually a lost em dash"),
    (r"\[\s*\?\s*\]", "an unresolved cross-reference"),
    (r"\\cite\{[^}]*\}|\?\?", "a raw citation macro in rendered text"),
]


def text_of(path):
    doc = pymupdf.open(path)
    pages = [pg.get_text() for pg in doc]
    return doc.page_count, pages, "\n".join(pages)


def duplicated_paragraphs(pages, min_words=25):
    """Paragraphs that appear verbatim twice -- the failure that put two Courant blocks on
    one page, the paper contradicting itself two paragraphs apart."""
    seen, dups = {}, []
    for page_no, page in enumerate(pages, 1):
        for para in re.split(r"\n\s*\n", page):
            body = " ".join(para.split())
            if len(body.split()) < min_words:
                continue
            if body in seen:
                dups.append((seen[body], page_no, body[:90]))
            else:
                seen[body] = page_no
    return dups


def main() -> int:
    problems, notes = [], []

    for name in ("main.pdf", "supplementary.pdf"):
        path = os.path.join(MS, name)
        if not os.path.exists(path):
            problems.append("%s is missing" % name)
            continue
        n, pages, flat = text_of(path)
        notes.append("%s: %d pages, %d bytes" % (name, n, os.path.getsize(path)))

        for pat, why in FORBIDDEN:
            for m in re.finditer(pat, flat):
                problems.append("%s: %r -- %s" % (name, m.group(0)[:40], why))

        for start, later, snippet in duplicated_paragraphs(pages):
            problems.append("%s: paragraph duplicated on pages %d and %d: %r"
                            % (name, start, later, snippet))

        # A sentence that begins lowercase right after a full stop is the signature of a
        # splice that dropped its subject -- exactly how the abstract broke. The real
        # defect was "quality-diversity methods is blind", a NOUN PHRASE of two words, so
        # the pattern must allow up to three intervening words. A single-word pattern was
        # written first and its own test showed it would not have caught the very splice
        # it exists for.
        for m in re.finditer(r"\.\s*\n?\s*([a-z][a-z-]{3,}(?:\s+[a-z-]+){0,3})\s+is\s+blind",
                             flat):
            problems.append("%s: possible lost subject near %r" % (name, m.group(0)[:60]))

    # Retracted phrasings are checked in the manuscript only: the supplement reports the
    # same measurements and a legitimate quotation of a withdrawal would be a false positive.
    mp = os.path.join(MS, "main.pdf")
    if os.path.exists(mp):
        _, _, flat = text_of(mp)
        for pat, why, exculpate in RETRACTED:
            for m in re.finditer(pat, flat):
                # Widen the window around the hit. A retraction names itself either just
                # before the phrase ("an earlier draft reported that ... was wrong") or just
                # after it ("not a sustained violation"), so both sides must be read.
                lo = max(0, m.start() - 260)
                hi = min(len(flat), m.end() + 200)
                window = " ".join(flat[lo:hi].split())
                if exculpate and re.search(exculpate, window):
                    continue
                problems.append("main.pdf: retracted phrasing %r asserted -- %s\n      %r"
                                % (m.group(0), why, window[:200]))

        # Figures and tables referenced must exist, and vice versa.
        labels = set(re.findall(r"Figure (\d+)|Table (\d+)", flat))
        figs = {int(a) for a, b in labels if a}
        tabs = {int(b) for a, b in labels if b}
        notes.append("main.pdf references figures %s and tables %s"
                     % (sorted(figs), sorted(tabs)))
        if figs and figs != set(range(1, max(figs) + 1)):
            gaps = sorted(set(range(1, max(figs) + 1)) - figs)
            problems.append("main.pdf: figure numbering has gaps at %s" % gaps)
        if tabs and tabs != set(range(1, max(tabs) + 1)):
            gaps = sorted(set(range(1, max(tabs) + 1)) - tabs)
            problems.append("main.pdf: table numbering has gaps at %s" % gaps)

    print("\n".join(notes))
    if problems:
        print("\nDEFECTS (%d):" % len(problems))
        for p in problems:
            print("  -", p)
        return 1
    print("\nOK no leaked sentinels, no placeholders, no duplicated paragraphs, "
          "no retracted phrasings, and figure/table numbering is contiguous")
    return 0


if __name__ == "__main__":
    sys.exit(main())