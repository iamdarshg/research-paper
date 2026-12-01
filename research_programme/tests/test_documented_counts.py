"""The documents must state the number of tests the suite actually has.

Reviewer 3's N10 was that five files said "104 tests" when the suite had 105. That is
not a typo anyone notices by proofreading, because the number is *plausible* in every
place it appears. It recurred immediately afterwards: while closing N10 the README was
set to 107 and then the suite grew to 129 through other work, and nothing failed.

So the count is checked the only way that cannot drift: collect the suite and compare.
This test is deliberately self-referential -- the count it checks includes this test --
because excluding it would mean maintaining an offset that could itself go stale.
"""
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)

# files that make a claim about how many tests exist, and the pattern that carries it
CLAIM_SITES = [
    ("README.md", r"#\s*(\d+)\s*tests"),
    ("README.md", r"^\s*tests/\s+(\d+)\s*tests", ),
    # `[^\d]{0,6}` rather than `.{0,4}`: a greedy dot walks into the number and captures its
# tail (`130` -> `0`), which is a wrong answer that looks like a drift report.
    ("FINAL_ACCEPTANCE.md", r"Tests green\*\*[^\d]{0,6}(\d+) passed"),
    ("FINAL_ACCEPTANCE.md", r"all read (\d+) tests"),
]


def _collected():
    """Ask pytest how many tests the suite collects, in a subprocess so this test's own
    collection state cannot affect the answer."""
# Tracked-only: the documents describe the committed tree, and collecting the
    # whole directory let two untracked modules make them claim tests no reader
    # can obtain. gd/testcount.py is the single definition.
    sys.path.insert(0, os.path.join(PROG, "gd"))
    from testcount import collected_tests
    n, _src = collected_tests(PROG, strict=True)
    return n


def _pdf_pages():
    """Page count of the built manuscript, so the README cannot describe a shorter paper.
    It said 34 pages while the manuscript was 39 -- the paper grew and nothing checked."""
    try:
        import pymupdf
        return int(pymupdf.open(os.path.join(PROG, "manuscript", "main.pdf")).page_count)
    except Exception:
        pytest.skip("the manuscript PDF is not built on this host")


def _pin_count():
    """How many values gd/verify_numbers.py actually pins."""
    sys.path.insert(0, PROG)
    from gd.verify_numbers import build_checks
    return len(build_checks())


def test_the_readme_describes_the_manuscript_it_actually_ships():
    with open(os.path.join(PROG, "README.md"), encoding="utf-8") as f:
        text = f.read()
    m = re.search(r"main\.pdf` \u2014 (\d+) pages", text)
    assert m, "the README no longer states a page count in the expected form"
    pages = _pdf_pages()
    assert int(m.group(1)) == pages, (
        f"README says {m.group(1)} pages, the built manuscript has {pages}")

    # The pin count may be stated or explicitly deferred to the audit, but it may not be
    # silently absent. Requiring a literal number here is what made this test chase its own
    # tail: every commit that added a pin invalidated a document that had quoted the old
    # count, and the only fix was another hand-typed number. The README now names the
    # governing check instead, and gd/audit_deliverables.py is what holds it true.
    m2 = re.search(r"pins (\d+) reported values", text)
    deferred = re.search(r"pins every reported value", text)
    assert m2 or deferred, (
        "the README neither states a pin count nor defers it to the audit; an unqualified "
        "silence is what lets a stale number survive")
    if m2:
        pins = _pin_count()
        assert int(m2.group(1)) == pins, (
            f"README says {m2.group(1)} pinned values, gd/verify_numbers.py pins {pins}")
    else:
        # Deferring is only legitimate if the deferral names the thing that enforces it.
        assert "audit_deliverables.py" in text, (
            "the README defers the pin count without naming the check that measures it")


def test_every_document_states_the_collected_test_count():
    n = _collected()
    assert n > 100, f"collection looks wrong: {n}"

    stale = []
    for name, pattern in CLAIM_SITES:
        path = os.path.join(PROG, name)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            text = f.read()
        hits = re.findall(pattern, text, re.M)
        for h in hits:
            if int(h) != n:
                stale.append(f"{name}: says {h} tests, the suite collects {n}")

    assert not stale, "the documented test count has drifted:\n  " + "\n  ".join(stale)
    print(f"\ndocumented test counts all agree with collection: {n}")


# per-file counts, keyed by the file the claim is about. These drift the same way the total
# does, and were stale by one in both directions when this guard was written.
FILE_CLAIMS = [
    ("CLAIMS_EVIDENCE_MATRIX.md", "test_topo_yield.py", r"test_topo_yield\.py`, (\d+) tests"),
    ("CLAIMS_EVIDENCE_MATRIX.md", "test_topo_gate.py", r"test_topo_gate\.py`, (\d+) tests"),
    ("CLAIMS_EVIDENCE_MATRIX.md", "test_retractions.py", r"test_retractions\.py` \((\d+) tests\)"),
    ("CLAIMS_EVIDENCE_MATRIX.md", "test_objective_geometry.py",
     r"test_objective_geometry\.py`\s*\n?\((\d+) tests\)"),
]


def _collected_in(module):
    out = subprocess.run(
        [sys.executable, "-m", "pytest", f"tests/{module}", "--collect-only", "-q"],
        cwd=PROG, capture_output=True, text=True, timeout=900,
    )
    m = re.search(r"(\d+) tests? collected", out.stdout or "")
    assert m, f"could not parse a count for {module}:\n{out.stdout[-1500:]}"
    return int(m.group(1))


def test_every_per_file_test_count_is_true():
    stale = []
    for doc, module, pattern in FILE_CLAIMS:
        path = os.path.join(PROG, doc)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            text = f.read()
        hits = [int(h) for h in re.findall(pattern, text, re.M)]
        if not hits:
            stale.append(f"{doc}: no per-file claim found for {module} (pattern went stale)")
            continue
        true_n = _collected_in(module)
        for h in hits:
            if h != true_n:
                stale.append(f"{doc}: says {module} has {h} tests, it has {true_n}")

    assert not stale, "a per-file test count has drifted:\n  " + "\n  ".join(stale)


def test_the_acceptance_document_quotes_the_spread_the_manuscript_quotes():
    """N6, one document higher.

    The acceptance document said "0.570 +- 0.077" in the paragraph that justifies the
    classification, while the manuscript had already been corrected to 0.570 +- 0.067
    (between-configuration, over the eighteen cell means) and said so elsewhere in the
    same file. Two numbers for one quantity, in the document that records the finding
    which fixed exactly that. This pins the pairing.
    """
    import json
    acc = open(os.path.join(PROG, "FINAL_ACCEPTANCE.md"), encoding="utf-8").read()
    o = json.load(open(os.path.join(PROG, "data", "oracle_ci.json"), encoding="utf-8"))
    cm = [r["A_posterior"]["mean"] for r in o["rows"]]
    g = sum(cm) / len(cm)
    sd = (sum((x - g) ** 2 for x in cm) / (len(cm) - 1)) ** 0.5
    assert abs(sd - 0.067354) < 1e-5

    why = acc[acc.index("## Why C and not B"):]
    why = why[:why.index("\n## ") if "\n## " in why else len(why)]
    # the configuration spread must appear at the precision it is quoted
    assert "0.570 \u00b1 0.067" in why, "the classification paragraph lost the quoted spread"
    # and the pooled spread must not be presented as the corrected value
    assert "Corrected to 0.570 \u00b1 0.077" not in why, "N6 reproduced in the acceptance document"
    # the discrepancy must be named, not hidden
    assert "N6" in why, "the paragraph must own that it reproduced N6"
