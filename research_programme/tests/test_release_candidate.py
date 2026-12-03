"""The release-candidate document must be regenerated, not typed, and must cover every claim.

Issue #55 asks that the pre-registered hypotheses and their dispositions be separated from the
subsequent analyses, and that each claim be classed as theorem, controlled measurement or
exploratory audit. Those are properties of the document, so they are checked here rather than
asserted in the document.
"""
import io
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
DOC = os.path.join(PROG, "RELEASE_CANDIDATE.md")


def _doc():
    return io.open(DOC, encoding="utf-8").read()


def test_the_document_is_exactly_what_the_generator_writes():
    """A hand edit would make it a second, unsourced description of the evidence."""
    before = _doc()
    r = subprocess.run([sys.executable, os.path.join(PROG, "gd", "make_release_candidate.py")],
                       cwd=PROG, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    after = _doc()
    assert before == after, (
        "RELEASE_CANDIDATE.md on disk differs from a fresh generation; it was edited by hand "
        "or the generator changed without regenerating the document")


def test_every_pre_registered_hypothesis_appears_with_its_disposition():
    import json
    truth = json.load(io.open(os.path.join(PROG, "data", "analysis_results.json"),
                              encoding="utf-8"))["falsifiers"]
    flat = _doc()
    for key, rec in truth.items():
        name = key.replace("_", "(") + (")" if "_" in key else "")
        assert "**%s**" % name in flat, "%s is missing from the hypothesis table" % name
        assert rec["status"] in flat, (
            "%s has status %s in the artefact and the document does not say so"
            % (name, rec["status"]))


def test_the_hypotheses_are_presented_separately_from_the_later_analyses():
    """The separation is the point of #55's second box, so it is asserted structurally."""
    flat = " ".join(_doc().split())
    assert "## 1. The pre-registered hypotheses" in flat
    assert "## 2. What is theorem, what is controlled measurement, what is exploratory" in flat
    # and the document must say that the pre-registered thesis was not what produced the paper
    assert re.search(r"none of them produced the paper's\s+result", flat), (
        "the document must state that the pre-registered hypotheses did not yield the result")
    assert re.search(r"not refuted and not confirmed", flat), (
        "a saturated falsifier set must not be reported as confirmation")


def test_every_claim_is_classified_exactly_once():
    """A claim in two buckets contradicts itself; a claim in none is unclassified."""
    flat = _doc()
    claims = sorted({m.group(1) for m in re.finditer(r"^\| (C\d+) \|", flat, re.M)})
    matrix = io.open(os.path.join(PROG, "CLAIMS_EVIDENCE_MATRIX.md"),
                     encoding="utf-8").read()
    declared = re.findall(r"^## (C\d+) \u2014 ", matrix, flags=re.M)
    assert len(claims) == len(set(claims)), "a claim appears in more than one section"
    missing = [c for c in declared if c not in claims]
    assert not missing, (
        "these claims are not classified as theorem, controlled or audit: %r" % (missing,))
    extra = [c for c in claims if c not in declared]
    assert not extra, "the document classifies claims that do not exist: %r" % (extra,)


def test_the_author_sign_off_list_covers_the_four_mandated_areas():
    flat = " ".join(_doc().split())
    for area in ("Venue and format", "Authorship", "AI-use disclosure",
                 "Corpus and data redistribution", "Remaining limitations"):
        assert area in flat, "the sign-off list omits %r" % area
    # it must be a list of decisions for the author, not decisions already taken
    assert re.search(r"listed, not made", flat), (
        "the sign-off list must state that nothing in it has been performed")
    assert "No submission, no publication, no merge to `main`" in flat


def test_the_document_does_not_claim_anything_was_submitted():
    flat = _doc().lower()
    for forbidden in ("has been submitted", "was submitted", "accepted for publication",
                      "we have published"):
        assert forbidden not in flat, "the release candidate claims %r" % forbidden