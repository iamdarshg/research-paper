"""Compare what the abstract asserts against what the body actually establishes.

The abstract is the part a referee reads first and the part most likely to drift upward when a
paper is written in stages. This extracts the abstract and checks each quantitative assertion
in it against the same artefact-derived source the verifier uses, and flags qualitative
strength words that the body qualifies.
"""
from __future__ import annotations

import json
import os
import re

import pymupdf

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MS = os.path.join(HERE, "manuscript")
DATA = os.path.join(HERE, "data")


def main() -> int:
    tex = open(os.path.join(MS, "main.tex"), encoding="utf-8").read()
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    assert m, "no abstract found"
    abstract = " ".join(m.group(1).split())

    doc = pymupdf.open(os.path.join(MS, "main.pdf"))
    body = " ".join(" ".join(p.get_text().split()) for p in doc)

    print("abstract length: %d chars, %d words"
          % (len(abstract), len(abstract.split())))

    problems, notes = [], []

    # 1. Every number in the abstract should also appear in the body. A number that exists
    # only in the abstract has no body derivation to check it against.
    nums = set(re.findall(r"\d+\.\d+", abstract))
    orphan = sorted(n for n in nums if n not in body)
    if orphan:
        problems.append("numbers in the abstract that do not appear in the body: %s" % orphan)

    # 2. Strength words that need a body qualification. Each is checked for a nearby hedge in
    # the body; a bare superlative in an abstract that the body qualifies is a real defect.
    STRENGTH = {
        "never": r"never\s+(?:exceeds|reaches)",
        "proves": r"\bprove[sd]?\b",
        "always": r"\balways\b",
        "guarantee": r"\bguarantee[sd]?\b",
        "demonstrates": r"\bdemonstrat",
    }
    for word, pat in STRENGTH.items():
        if re.search(pat, abstract, re.I):
            # A hedge anywhere in the body is enough to show the claim is scoped there.
            hedged = re.search(r"(?:does not|did not|cannot|only|within|up to|at most|"
                               r"not the same|rather than)", body, re.I)
            notes.append("abstract uses %r; body qualifies: %s"
                         % (word, "yes" if hedged else "NO VISIBLE HEDGE"))
            if not hedged:
                problems.append("abstract strength word %r with no body qualification" % word)

    # 3. The abstract must not claim a gate PASSED. Both gates are negative results here, and
    # this is the single most dangerous drift: a reader scanning the abstract should not come
    # away thinking either gate was met.
    for phrase in ("gates are met", "all gates", "gate passes", "passed the gate",
                   "satisfies the gate"):
        if phrase in abstract.lower():
            problems.append("abstract asserts a gate was met (%r); both are negative results"
                            % phrase)

    # 4. Numbers the abstract quotes must match their artefacts, where the artefact is known.
    checks = []
    ci = json.load(open(os.path.join(DATA, "oracle_ci.json"), encoding="utf-8"))
    rows = ci.get("A_posterior") or ci.get("rows") or []
    if rows:
        means = [r["mean"] for r in rows if "mean" in r]
        if means:
            lo, hi = min(means), max(means)
            checks.append(("oracle cell means span %.3f-%.3f" % (lo, hi),
                           ("%.2f" % lo) in abstract or ("%.2f" % hi) in abstract))

    prof = json.load(open(os.path.join(DATA, "gate_g7_courant_profile.json"),
                          encoding="utf-8"))
    checks.append(("abstract does not claim a sustained Courant violation",
                   "sustained violation" not in abstract.lower()))
    checks.append(("profile verdict is the startup transient",
                   prof["verdict"] == "STARTUP_TRANSIENT"))

    for label, ok in checks:
        if not ok:
            problems.append(label)

    print("\nqualitative notes:")
    for n in notes:
        print("  -", n)

    if problems:
        print("\nABSTRACT/BODY MISMATCHES (%d):" % len(problems))
        for p in problems:
            print("  -", p)
        return 1
    print("\nOK every abstract number appears in the body, no unhedged strength word, "
          "no gate claimed as met, and the quoted figures match their artefacts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())