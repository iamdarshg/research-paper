"""Deliverable consistency audit.

Every number the package quotes about itself -- page count, test count, pin count, byte size,
claim count -- must agree across README, state.json, FINAL_ACCEPTANCE.md and the artefacts.
This is the check that catches the class of defect we hit three times: a generated document
whose counts were typed by hand and drifted.

Read-only. Returns non-zero if anything disagrees, and prints the disagreeing sources so the
fix is obvious rather than guessed.

Usage:  python gd/audit_deliverables.py [--fix-state]
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
REPO = os.path.dirname(PROG)

README = os.path.join(PROG, "README.md")
STATE = os.path.join(PROG, "state.json")
ACCEPT = os.path.join(PROG, "FINAL_ACCEPTANCE.md")
MATRIX = os.path.join(PROG, "CLAIMS_EVIDENCE_MATRIX.md")
PDF = os.path.join(PROG, "manuscript", "main.pdf")
TEX = os.path.join(PROG, "manuscript", "main.tex")
BIB = os.path.join(PROG, "manuscript", "refs.bib")


def read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def pdf_pages():
    try:
        import pymupdf
    except ImportError:  # pragma: no cover
        return None
    with pymupdf.open(PDF) as doc:
        return doc.page_count


def collected_tests():
    """Ask pytest, do not count files or guess."""
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "--collect-only", "-q"],
        cwd=PROG, capture_output=True, text=True, encoding="utf-8",
    )
    m = re.search(r"(\d+)\s+tests?\s+collected", proc.stdout or "")
    if not m:
        raise SystemExit("could not collect the suite; refusing to report a test count")
    return int(m.group(1))


def pin_count():
    """Import the verifier and count its checks -- the same source the build uses."""
    if PROG not in sys.path:
        sys.path.insert(0, PROG)
    from gd import verify_numbers
    return len(verify_numbers.build_checks())


def claim_count():
    text = read(MATRIX)
    ids = re.findall(r"^## (C\d+)", text, re.M)
    return ids


def bib_counts():
    text = read(BIB)
    entries = len(re.findall(r"^@", text, re.M))
    tex = read(TEX)
    cited = set()
    for m in re.finditer(r"\\cite[a-z]*\{([^}]*)\}", tex):
        for key in m.group(1).split(","):
            cited.add(key.strip())
    keys = set(re.findall(r"^@\w+\{([^,]+),", text, re.M))
    return entries, len(cited & keys), sorted(cited - keys)


def current_claims_only(acc):
    """Drop the reviewer-findings tables before scanning for stale counts.

    Those tables quote what a reviewer said at the time ("Suite is 81 tests, not 71"), which is a
    historical record and must not be rewritten to match today's suite -- that would falsify the
    finding. Only the document's own claims about itself are audited.
    """
    kept = []
    skipping = False
    for line in acc.splitlines():
        if line.startswith("## ") and "findings" in line.lower():
            skipping = True
            continue
        if skipping and line.startswith("## ") and "findings" not in line.lower():
            skipping = False
        if not skipping:
            kept.append(line)
    return "\n".join(kept)


def main() -> int:
    problems = []

    pages = pdf_pages()
    nbytes = os.path.getsize(PDF)
    ntests = collected_tests()
    npins = pin_count()
    cids = claim_count()
    nent, ncited, missing = bib_counts()
    state = json.loads(read(STATE))
    acc = read(ACCEPT)
    acc_current = current_claims_only(acc)
    rd = read(README)

    facts = {
        "pages": pages,
        "tests": ntests,
        "pins": npins,
        "claims": len(cids),
        "bib_entries": nent,
        "bib_cited": ncited,
        "pdf_bytes": nbytes,
    }
    print("measured facts:")
    for k, v in facts.items():
        print(f"  {k:12s} {v}")
    print()

    # --- state.json must agree with the measurements ---
    if state.get("manuscript", {}).get("pages") != pages:
        problems.append(
            "state.json manuscript.pages = %r but the PDF has %d pages"
            % (state.get("manuscript", {}).get("pages"), pages))
    if state.get("manuscript", {}).get("bytes") != nbytes:
        problems.append(
            "state.json manuscript.bytes = %r but the PDF is %d bytes"
            % (state.get("manuscript", {}).get("bytes"), nbytes))
    if state.get("tests", {}).get("count") != ntests:
        problems.append(
            "state.json tests.count = %r but pytest collects %d"
            % (state.get("tests", {}).get("count"), ntests))
    pins_in_state = state.get("manuscript", {}).get("number_verifier", "")
    m = re.search(r"(\d+)\s+reported", str(pins_in_state))
    if not m or int(m.group(1)) != npins:
        problems.append(
            "state.json number_verifier says %r but the verifier holds %d pins"
            % (pins_in_state, npins))
    for key in ("round", "phase", "classification", "deadline"):
        if key not in state:
            problems.append("state.json is missing the %r key" % key)

    # --- README must state the same counts it can state ---
    m = re.search(r"(\d+)\s+pages", rd)
    if m and int(m.group(1)) != pages:
        problems.append("README says %s pages, the PDF has %d" % (m.group(1), pages))
    for tm in re.finditer(r"\b(\d{2,4})\s+tests\b", rd):
        if int(tm.group(1)) != ntests:
            problems.append("README says %s tests, pytest collects %d"
                            % (tm.group(1), ntests))
    bm = re.search(r"(\d+)\s+(?:verified\s+)?bibliography\s+entries", rd)
    if bm and int(bm.group(1)) != nent:
        problems.append("README says %s bib entries, refs.bib has %d"
                        % (bm.group(1), nent))

    # --- the acceptance document must agree too, outside its quoted findings ---
    am = re.search(r"(\d+)\s+pages", acc_current)
    if am and int(am.group(1)) != pages:
        problems.append("FINAL_ACCEPTANCE says %s pages, the PDF has %d"
                        % (am.group(1), pages))
    for tm in re.finditer(r"\b(\d{2,4})\s+(?:collected\s+)?tests\b", acc_current):
        if int(tm.group(1)) != ntests:
            problems.append("FINAL_ACCEPTANCE says %s tests, pytest collects %d"
                            % (tm.group(1), ntests))
    ap = re.search(r"pins\s+(\d+)\s+reported", acc_current)
    if ap and int(ap.group(1)) != npins:
        problems.append("FINAL_ACCEPTANCE says %s pins, verifier holds %d"
                        % (ap.group(1), npins))

    # --- every claim the verifier pins must have a matrix entry ---
    verified_ids = set(re.findall(r'"(C\d+)', read(os.path.join(HERE, "verify_numbers.py"))))
    undeclared = sorted(verified_ids - set(cids), key=lambda s: int(s[1:]))
    if undeclared:
        problems.append(
            "the verifier pins claims with no matrix entry: %s" % ", ".join(undeclared))

    # --- citations must all resolve ---
    if missing:
        problems.append("cited but absent from refs.bib: %s" % ", ".join(missing))

    print("claim headings: %s" % ", ".join(cids))
    print()

    if problems:
        print("INCONSISTENT (%d):" % len(problems))
        for p in problems:
            print("  - " + p)
        return 1

    print("OK every self-described count agrees with its measurement, "
          "every pinned claim has a matrix entry, and every citation resolves")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())