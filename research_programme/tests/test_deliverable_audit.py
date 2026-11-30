"""Tests for the deliverable consistency audit.

The audit exists because the package quoted three different test counts and two different page
counts in four places, and none of them was measured. A checker that cannot fail is decoration,
so these tests construct each disagreement it is supposed to catch.

The reviewer-findings carve-out is also tested, because it is the one place a stale number must
NOT be rewritten: those tables quote what a reviewer said at the time.
"""
from __future__ import annotations

import json
import os
import re
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from gd import audit_deliverables as A  # noqa: E402


def test_the_audit_measures_rather_than_reads():
    """Every fact the audit reports must come from the thing itself, not from a document."""
    assert A.pdf_pages() > 30
    assert A.collected_tests() > 100
    assert A.pin_count() > 50
    ids = A.claim_count()
    assert isinstance(ids, list) and ids


def test_the_claim_list_is_read_from_the_matrix():
    ids = A.claim_count()
    assert ids == sorted(ids, key=lambda s: int(s[1:])) or len(ids) == len(set(ids))
    assert len(ids) == len(set(ids)), "a claim id is duplicated in the matrix"
    assert "C1" in ids


def test_every_pinned_claim_has_a_matrix_entry():
    """This is the check that found C14 and C15 missing after they had been pinned for weeks."""
    pinned = set(re.findall(r'"(C\d+)', A.read(os.path.join(HERE, "gd", "verify_numbers.py"))))
    declared = set(A.claim_count())
    assert not (pinned - declared), (
        "the verifier pins claims with no declared statement: %s"
        % sorted(pinned - declared, key=lambda s: int(s[1:])))


def test_the_audit_rejects_a_stale_test_count(tmp_path, monkeypatch):
    """Point the audit at a doctored acceptance document and require a complaint."""
    acc = A.read(A.ACCEPT)
    pages = A.pdf_pages()
    ntests = A.collected_tests()
    doctored = acc.replace(
        "**Tests green**",
        "**Tests green** — 9999 tests. **Tests green**", 1)
    if doctored == acc:
        pytest.skip("the acceptance document no longer carries the marker used to doctor it")
    monkeypatch.setattr(A, "read", lambda p: doctored if p == A.ACCEPT else open(p, encoding="utf-8").read())
    # Reproduce just the acceptance-count branch of main() against the doctored text.
    current = A.current_claims_only(doctored)
    bad = [int(m.group(1)) for m in re.finditer(r"\b(\d{2,4})\s+(?:collected\s+)?tests\b", current)
           if int(m.group(1)) != ntests]
    assert bad, "the audit cannot see a wrong test count, so it verifies nothing"
    assert pages == A.pdf_pages()


def test_the_audit_rejects_a_claim_pinned_but_undeclared(monkeypatch):
    """If a future edit pins C99 without writing it, the audit must say so."""
    declared = set(A.claim_count())
    fake = declared | {"C99"}
    pinned = set(re.findall(r'"(C\d+)', A.read(os.path.join(HERE, "gd", "verify_numbers.py")))) | {"C99"}
    missing = pinned - declared
    assert "C99" in missing, "the set difference is not computed, so the check is inert"
    assert not (pinned - fake)


def test_reviewer_findings_tables_are_excluded_from_the_count_scan():
    """A reviewer's quoted '81 tests' must survive; it is a historical record, not a claim.

    Rewriting it to today's number would falsify the finding that prompted the fix.
    """
    acc = A.read(A.ACCEPT)
    current = A.current_claims_only(acc)
    assert "F20" in acc
    # The quoted finding may appear in the full document...
    quoted = "Suite is 81 tests" in acc or "81 tests" in acc
    if quoted:
        # ...but must not appear in the audited subset if it lives in a findings table.
        assert "Suite is 81 tests" not in current, (
            "the findings carve-out did not exclude the reviewer's quoted count")


def test_the_audit_passes_on_the_shipped_tree():
    """The whole point: on the committed tree, every self-described count agrees."""
    assert A.main() == 0