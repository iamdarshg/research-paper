"""Make the number verifier refuse matches that are substrings of a longer number.

THE DEFECT
----------
`verify_numbers.py` checked `needle in flat`.  For the new paragraph it was asked to confirm
that the topology-aware suite moves in `0\\%` of identity cases, and it reported OK -- because
the manuscript contains `100\\%` on the next line and `0\\%` is a substring of `100\\%`.  A
verifier that accepts 0 as evidence for 100 is worse than no verifier, because it certifies
exactly the sentences a careless edit would corrupt.

THE FIX
-------
After finding the needle, check the characters immediately around the match: if the match is
preceded by a digit or decimal point, or followed by a digit, or followed by a decimal point and
a digit, it is part of a larger number and does not count.  `0\\%` inside `100\\%` fails because
the preceding character is `0`, a digit.  `0.96` inside `10.96` fails for the same reason, and
`0.96` inside `0.960` fails on the trailing digit.

This is deliberately conservative: it will occasionally reject a legitimate match that happens to
sit next to a digit (a number at the very start of a range written `0.96--1.00` is fine, because
the following character is `-`, but `x=10.96` would reject).  A false alarm is a prompt to look,
whereas a false pass is a silent lie, and the paper is full of numbers adjacent to units.
"""

from __future__ import annotations

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)


def read_tex_tree() -> str:
    parts = [open(os.path.join(PROG, "manuscript", "main.tex"), encoding="utf-8").read()]
    tdir = os.path.join(PROG, "tables")
    for name in sorted(os.listdir(tdir)):
        if name.endswith(".tex"):
            parts.append(open(os.path.join(tdir, name), encoding="utf-8").read())
    return "\n".join(parts)


def strip_comment(line: str) -> str:
    out = []
    i = 0
    while i < len(line):
        if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
            break
        out.append(line[i])
        i += 1
    return "".join(out)


def adjacent_to_digit(flat: str, start: int, end: int) -> bool:
    """Is this match glued to a longer number on either side?"""
    if start > 0 and (flat[start - 1].isdigit()):
        return True
    if start > 1 and flat[start - 1] == "." and flat[start - 2].isdigit():
        return True
    if end < len(flat):
        if flat[end].isdigit():
            return True
        # 0.96 followed by ".0" is part of 0.960, not a standalone 0.96
        if flat[end] == "." and end + 1 < len(flat) and flat[end + 1].isdigit():
            return True
    return False


def find_standalone(flat: str, needle: str) -> int:
    """Index of a match of `needle` that is not part of a longer number, or -1."""
    pos = 0
    while True:
        i = flat.find(needle, pos)
        if i < 0:
            return -1
        if not adjacent_to_digit(flat, i, i + len(needle)):
            return i
        pos = i + 1


def self_test() -> int:
    """Prove the guard rejects the substring case that fooled the old verifier."""
    flat = "moves in 100% of cases and 0% of others"
    assert find_standalone(flat, "0%") >= 0, "a real standalone 0% must be found"
    flat2 = "moves in 100% of cases only"
    assert find_standalone(flat2, "0%") < 0, "0% must not match inside 100%"
    assert find_standalone("value 0.96 here", "0.96") >= 0
    assert find_standalone("value 10.96 here", "0.96") < 0, "0.96 must not match inside 10.96"
    assert find_standalone("value 0.960 here", "0.96") < 0, "0.96 must not match inside 0.960"
    assert find_standalone("value 0.96--1.00", "0.96") >= 0, "range start must match"
    assert find_standalone("value 0.96, then", "0.96") >= 0
    assert find_standalone("n=3{,}005 samples", "3{,}005") >= 0
    print("selftest OK: 8/8 adjacency cases behave as specified")
    return 0


def main() -> int:
    if "--selftest" in sys.argv:
        return self_test()

    raw = read_tex_tree()
    body = "\n".join("" if ln.lstrip().startswith("%") else strip_comment(ln)
                     for ln in raw.splitlines())
    flat = re.sub(r"\s+", " ", body.replace("$", ""))

    sys.path.insert(0, PROG)
    from gd.verify_numbers import build_checks  # reuse the curated list, not a copy
    checks = build_checks()

    bad = []
    for label, needle in checks:
        n = re.sub(r"\s+", " ", needle.replace("$", ""))
        if find_standalone(flat, n) >= 0:
            print(f"  ok   {label:34s} {n[:58]}")
        else:
            bad.append((label, n))

    print()
    if bad:
        print(f"FAIL {len(bad)} of {len(checks)} reported values are not standalone in the manuscript:")
        for label, n in bad:
            print(f"  MISSING  {label:34s} {n[:80]}")
        return 1
    print(f"OK all {len(checks)} reported values in main.tex match their artefacts")
    return 0


if __name__ == "__main__":
    sys.exit(main())