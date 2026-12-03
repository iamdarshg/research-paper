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
    """How many tests the package ships, from the one shared definition.

    "Ships" means git tracks it: an untracked module is not part of the deliverable,
    so a document that counts it describes a tree no reader can obtain. Four copies
    of the collection command is exactly how the three-way disagreement started, so
    this delegates to gd/testcount.py like the other consumers.
    """
    if os.path.join(PROG, "gd") not in sys.path:
        sys.path.insert(0, os.path.join(PROG, "gd"))
    from testcount import collected_tests as _count
    n, _src = _count(PROG, strict=True)
    return n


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



# --- the mandate's deliverables, as concrete paths -------------------------------
# The audit above checks that the package's self-description is internally consistent.
# It cannot notice a deliverable that was never written, because nothing describes it.
# Four of these were missing when the package was first called complete (the supplementary
# material, dataset provenance, the limitations register and the resource report), and
# they were found by hand. This table is the fix: the mandate's list, each item bound to
# a path that either exists or does not.
DELIVERABLES = [
    ("compiled manuscript PDF", ["manuscript/main.pdf"]),
    ("LaTeX source", ["manuscript/main.tex"]),
    ("verified bibliography", ["manuscript/refs.bib"]),
    ("supplementary material", ["manuscript/supplementary.tex",
                                "manuscript/supplementary.pdf"]),
    ("integrated implementation", ["gd/model.py", "gd/splits.py", "tests"]),
    ("experimental configurations", ["gd/stage_a.py", "gd/stage_a_pop.py",
                                     "data/stage_a_full.jsonl"]),
    ("immutable split manifests", ["data/split_train.npy", "data/split_val.npy",
                                   "data/split_train_48.npy", "data/split_val_48.npy"]),
    ("dataset provenance", ["DATASET_PROVENANCE.md"]),
    # the weights themselves are 140 MB and deliberately not committed; what ships is
    # a sha256 manifest plus the commands that regenerate them, which is what the
    # mandate asks for large files. Pointing this row at "runs" passed only on the
    # author's disk and failed on a clean clone -- the audit catching its own scope bug.
    ("model checkpoints", ["data/checkpoint_manifest.json"]),
    ("raw experimental results", ["data/stage_a_full.jsonl", "data/stage_a_48.jsonl"]),
    ("figures and tables", ["figs", "tables"]),
    ("baseline comparisons", ["data/gate_g1_discriminative.json", "data/topo_gate.json",
                              "data/connectivity_all3.json"]),
    ("statistical analysis scripts", ["gd/analyze.py", "gd/topo_stats.py"]),
    ("literature and novelty matrix", ["literature/PRIOR_ART_MATRIX.md",
                                       "literature/NOVELTY_VERDICT.md"]),
    ("claim evidence matrix", ["CLAIMS_EVIDENCE_MATRIX.md"]),
    ("independent reviewer reports", ["REVIEWER_FINDINGS_1.md", "REVIEWER_FINDINGS_2.md",
                                      "REVIEWER_FINDINGS_3.md"]),
    ("limitations register", ["LIMITATIONS.md"]),
    ("reproduction instructions", ["README.md", "FRESH_CLONE.md"]),
    ("resource and latency report", ["RESOURCE_ACCOUNTING.md"]),
    ("integrated git branch", [".git"]),
    ("author-facing summary", ["FINAL_ACCEPTANCE.md"]),
    ("scientific readiness assessment", ["FINAL_ACCEPTANCE.md"]),
]


def deliverables(problems):
    """Every mandate deliverable must resolve to a real, non-empty path."""
    absent = []
    for label, paths in DELIVERABLES:
        for rel in paths:
            p = os.path.join(REPO if rel == ".git" else PROG, rel)
            if not os.path.exists(p):
                absent.append("%s (%s)" % (label, rel))
            elif os.path.isfile(p) and os.path.getsize(p) == 0:
                absent.append("%s (%s is empty)" % (label, rel))
            elif os.path.isdir(p) and not os.listdir(p):
                absent.append("%s (%s is an empty directory)" % (label, rel))
    if absent:
        problems.append("deliverables absent: " + "; ".join(absent))
    # the reproduction instructions must actually name the command that rebuilds the paper
    if "build_paper.py" not in read(README):
        problems.append("README.md does not name gd/build_paper.py, so it does not tell a "
                        "reader how to rebuild the paper")
    bad = {a.split(" (")[0] for a in absent}
    return len(DELIVERABLES) - len(bad)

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
    if not m:
        problems.append("README states no page count, so the check that it is current "
                        "cannot run")
    elif int(m.group(1)) != pages:
        problems.append("README says %s pages, the PDF has %d" % (m.group(1), pages))
    # Tables and figures were never checked, and that is why they drifted: the README said
    # "7 tables, 5 figures" while the manuscript held 10 and 8, and no check could see it
    # because only the page count had one. Measure them from the sources the README
    # describes -- labelled floats plus any unlabelled float environment -- and require
    # agreement. A count of 0 is treated as unmeasurable rather than as a pass.
    def _float_count(env):
        alltex = read(os.path.join(PROG, "manuscript", "main.tex"))
        for inc in re.findall(r"\\input\{([^}]+)\}", alltex):
            cand = inc if inc.endswith(".tex") else inc + ".tex"
            fp = os.path.join(PROG, "manuscript", cand)
            if os.path.exists(fp):
                alltex += read(fp)
        labels = set(re.findall(r"\\label\{(%s:[^}]+)\}" % env, alltex))
        packed = len(re.findall(r"\\begin\{%s\*?\}" % env, alltex))
        return max(len(labels), packed)

    for env, word in (("table", "tables"), ("figure", "figures")):
        n_measured = _float_count(env)
        mm = re.search(r"(\d+)\s+" + word + r"\b", rd)
        if n_measured == 0:
            problems.append("the manuscript has no measurable %s, so the README's %s count "
                            "cannot be checked" % (word, word))
        elif not mm:
            problems.append("README states no %s count, so the check that it is current "
                            "cannot run" % word)
        elif int(mm.group(1)) != n_measured:
            problems.append("README says %s %s, the manuscript has %d"
                            % (mm.group(1), word, n_measured))

    for tm in re.finditer(r"\b(\d{2,4})\s+tests\b", rd):
        if int(tm.group(1)) != ntests:
            problems.append("README says %s tests, pytest collects %d"
                            % (tm.group(1), ntests))
    # Fail closed, but accept a deferral. An `if m and ...` guard skips silently when the
    # sentence it checks is reworded, which is how the README lost its pin count once: the
    # regex stopped matching, the audit stopped checking, and nothing reported the loss.
    #
    # The README now defers the count instead of quoting it, which is the better design --
    # a literal number is a hand-typed number that every new pin invalidates. A deferral is
    # legitimate only if it names the check that measures the count, so that is what is
    # required here. Silence, or a deferral pointing at nothing, is a failure.
    if "verify_numbers" in rd:
        rpm = re.search(r"pins\s+(?:all\s+)?(\d+)\s+reported", rd)
        deferred = re.search(r"pins every reported value", rd)
        if rpm:
            if int(rpm.group(1)) != npins:
                problems.append("README says %s pins, the verifier holds %d"
                                % (rpm.group(1), npins))
        elif deferred:
            if "audit_deliverables.py" not in rd:
                problems.append(
                    "README defers the pin count to an unnamed check; name "
                    "gd/audit_deliverables.py or state the count")
        else:
            problems.append(
                "README describes gd/verify_numbers.py but neither states a pin count nor "
                "defers it to gd/audit_deliverables.py, so the check that it is current "
                "cannot run")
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

    n_deliv = deliverables(problems)
    print("deliverables: %d of %d resolve to a non-empty path"
          % (n_deliv, len(DELIVERABLES)))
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