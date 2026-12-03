"""A claim-range in a document must cover the claims that exist.

The README said "C1-C25" while CLAIMS_EVIDENCE_MATRIX.md had grown to C26. Nothing checked it,
because the audit checks claim *headings* against the matrix, not whether a document that ranges
over them names the right upper bound. This is the same class as the pin-count and page-count
drift: a number typed by hand into a document about the documents.
"""
import io
import os
import re

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
MATRIX = os.path.join(PROG, "CLAIMS_EVIDENCE_MATRIX.md")


def _matrix_claim_numbers():
    text = io.open(MATRIX, encoding="utf-8").read()
    return sorted(int(m.group(1)) for m in re.finditer(r"^## C(\d+)\b", text, re.M))


def _documents_that_range_over_claims():
    """Every shipped document that writes a C<n>-C<m> range."""
    out = []
    for name in ("README.md", "FINAL_ACCEPTANCE.md", "CLAIMS_EVIDENCE_MATRIX.md"):
        p = os.path.join(PROG, name)
        if os.path.exists(p):
            out.append((name, io.open(p, encoding="utf-8").read()))
    return out


def test_the_claim_matrix_is_contiguous():
    nums = _matrix_claim_numbers()
    assert nums, "no claim headings found; the matrix was renamed or emptied"
    assert nums == list(range(1, len(nums) + 1)), (
        "claim numbers are not contiguous from C1: %r" % (nums,))


def test_every_stated_claim_range_covers_the_last_claim():
    nums = _matrix_claim_numbers()
    last = max(nums)
    bad = []
    for name, text in _documents_that_range_over_claims():
        for m in re.finditer(r"C(\d+)\s*[\u2013\-]\s*C(\d+)", text):
            lo, hi = int(m.group(1)), int(m.group(2))
            if hi < last:
                bad.append("%s says C%d-C%d but C%d exists" % (name, lo, hi, last))
            if lo != 1:
                bad.append("%s starts its range at C%d rather than C1" % (name, lo))
    assert not bad, "\n".join(bad)


def test_the_readme_points_at_a_candidate_branch_and_its_document():
    """Issue #55 asked for the canonical path and release status to be obvious in the README."""
    text = io.open(os.path.join(PROG, "README.md"), encoding="utf-8").read()
    flat = " ".join(text.split())
    assert "research/identifiability-gap" in flat, (
        "the README does not name the candidate branch, so a reader cannot tell which branch is "
        "the paper")
    assert re.search(r"not merged to it|not merged|is not merged", flat), (
        "the README must say the candidate is unmerged rather than implying it shipped")
    assert "manuscript/main.tex" in flat and "manuscript/main.pdf" in flat
    # and it must warn a reader off the older draft, which is a different paper
    assert re.search(r"do not read it as the same paper|different document", flat, re.I), (
        "the README must separate main's older draft from this manuscript")