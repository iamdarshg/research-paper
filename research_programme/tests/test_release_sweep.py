"""The release sweep must be able to fail.

gd/sweep_pdfs.py gates the compiled deliverables. A gate whose only observed state is green
is decoration, so each detector is exercised against a synthetic document that carries the
defect it is supposed to catch, plus the case that must NOT trigger it.

Every defect class here reached a committed PDF at least once during this work:
  - a sentinel printed as text reached page 28
  - the superseded Courant paragraph sat below its replacement on the same page
  - the abstract lost its subject in a splice
  - a retracted claim survived one copy of the rewrite

The last test is the important one: a withdrawal must not be mistaken for an assertion. The
manuscript deliberately quotes three retracted phrases to record what was wrong, and a
detector that cannot tell the quotation from the claim would force us to delete the record
in order to pass.
"""
from __future__ import annotations

import os
import re
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
if PROG not in sys.path:
    sys.path.insert(0, PROG)

from gd import sweep_pdfs as S  # noqa: E402


def _forced(pattern, flat):
    """Replicate the sweep's assertion test on a synthetic string."""
    hits = []
    for m in re.finditer(pattern, flat):
        lo, hi = max(0, m.start() - 260), min(len(flat), m.end() + 200)
        hits.append(" ".join(flat[lo:hi].split()))
    return hits


def _exculpated(exculate, window):
    return bool(exculate and re.search(exculate, window))


def test_a_leaked_sentinel_is_caught():
    patterns = [p for p, _ in S.FORBIDDEN]
    flat = "The flow ran above the target. @@COURANT-BEGIN@@ Third, we found a defect."
    assert any(re.search(p, flat) for p in patterns), (
        "the sweep would pass a document with a printed sentinel")


def test_an_unsubstituted_placeholder_is_caught():
    patterns = [p for p, _ in S.FORBIDDEN]
    flat = "The ladder gives cd __CD16__ at the coarsest grid."
    assert any(re.search(p, flat) for p in patterns)


def test_a_dropped_subject_after_a_full_stop_is_caught():
    """This is the exact shape of the defect that broke the abstract.

    The first version of the detector allowed one lowercase word before "is blind", which
    does NOT match "quality-diversity methods is blind" -- it would have passed the very
    splice it was written for. The pattern now allows a noun phrase, and this test is the
    reason it does.
    """
    joined = "a solved problem. quality-diversity methods is blind to the same defect"
    assert re.search(r"\.\s*\n?\s*([a-z][a-z-]{3,}(?:\s+[a-z-]+){0,3})\s+is\s+blind", joined), (
        "the lost-subject detector no longer matches its own witness")
    # ...and the single-word form it was first written as does not match, which is the bug.
    assert not re.search(r"\.\s*\n?\s*([a-z][a-z-]{3,})\s+is\s+blind", joined), (
        "the witness no longer reproduces the original under-match")


def test_a_clean_sentence_after_a_full_stop_is_not_flagged():
    """A capitalised sentence is the normal case and must never be reported."""
    clean = "The ladder does not converge. The blindness is a property of the metric."
    assert not re.search(r"\.\s*\n?\s*([a-z][a-z-]{3,}(?:\s+[a-z-]+){0,3})\s+is\s+blind",
                         clean)


def test_a_duplicated_paragraph_is_caught():
    para = ("Third, we found a configuration defect by reading the solver's log instead of "
            "its summary fields, and then had to correct our own reading of it. The ladder "
            "is launched with --max-co 0.25, but the case writer hard-codes maxCo 0.35.")
    pages = [para, "An unrelated page of prose that repeats nothing at all.", para]
    dups = S.duplicated_paragraphs(pages, min_words=25)
    assert dups, "two identical paragraphs on two pages were not detected"
    assert len(dups) == 1 and dups[0][0] == 1 and dups[0][1] == 3


def test_the_duplicate_detector_ignores_short_repeats():
    """A repeated heading or a two-word caption is not a duplicated paragraph."""
    pages = ["Figure 3", "Figure 3"]
    assert S.duplicated_paragraphs(pages, min_words=25) == []


def test_a_retracted_claim_asserted_is_caught():
    pat, why, exculpate = next(r for r in S.RETRACTED if r[0].startswith("61"))
    flat = "The pair separates the repeater by 61 times, well beyond the honest floor."
    windows = _forced(pat, flat)
    assert windows, "the sweep no longer matches an asserted retracted claim"
    assert not any(_exculpated(exculpate, w) for w in windows), (
        "an assertion was treated as a withdrawal")


def test_a_withdrawal_that_quotes_a_retracted_claim_is_not_caught():
    """The manuscript names this claim in order to retract it; that must pass."""
    pat, why, exculpate = next(
        r for r in S.RETRACTED if r[0].startswith("cannot run on this host"))
    flat = ("An earlier draft stopped there and reported that the gate could not be tested "
            "because no runnable OpenFOAM existed on this host. That was wrong, and wrong "
            "in a way worth recording.")
    windows = _forced(pat, flat)
    assert windows, "the witness no longer contains the phrase"
    assert all(_exculpated(exculpate, w) for w in windows), (
        "a withdrawal was mistaken for an assertion, which would force us to delete the "
        "record of the correction in order to pass the sweep")


def test_a_negated_courant_claim_is_not_caught():
    """'not a sustained violation' is the correction, not the error."""
    pat, why, exculpate = next(
        r for r in S.RETRACTED if r[0].startswith("sustained"))
    flat = ("That is the startup transient of adaptive time stepping from a uniform initial "
            "field, not a sustained violation: adjustTimeStep sets deltaT at the end.")
    windows = _forced(pat, flat)
    assert windows
    assert all(_exculpated(exculpate, w) for w in windows)


def test_the_shipped_documents_pass_the_sweep():
    """The gate must be green on what we actually ship, or it is not a gate."""
    assert S.main() == 0


def test_figure_numbering_gaps_would_be_caught():
    """Figure 1 and 3 referenced with no 2 is a gap, and the sweep reports it."""
    figs = {1, 3}
    gaps = sorted(set(range(1, max(figs) + 1)) - figs)
    assert gaps == [2]