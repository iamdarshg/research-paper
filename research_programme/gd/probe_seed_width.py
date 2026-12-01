"""Prove P13 catches the exact mistake it was written for, and restores everything.

Reverts each defect one at a time (never two at once -- reverting two at once and
seeing one complaint tells you nothing about which defect the pin caught), then
checks the pin reports failure, then restores the file byte for byte.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
TEX = os.path.join(PROG, "manuscript", "main.tex")


def digest(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def gate():
    """Run the verifier and return (ok, p13_line)."""
    r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "verify_numbers.py")],
                       cwd=PROG, capture_output=True, text=True)
    line = ""
    for ln in (r.stdout + r.stderr).splitlines():
        if "P13" in ln:
            line = ln.strip()
    return r.returncode == 0, line


def main():
    before = digest(TEX)
    src0 = io.open(TEX, encoding="utf-8", newline="").read()

    ok, line = gate()
    print("clean      : ok=%s  %s" % (ok, line[:150]))
    if not ok:
        raise SystemExit("the pin does not hold on the clean tree; fix that first")

    # The four defects, each of which the pin must catch.
    defects = [
        ("abstract reverts to 'between seeds, not widths'",
         r"$57\%$ of that variance is \emph{within} a width rather than across widths",
         r"$57\%$ of that variance is between seeds, not widths"),
        ("body reverts to the seed gloss",
         r"the seed main effect is $2\%$---but width$\times$seed interaction at $55\%$",
         r"i.e.\ between training seeds"),
        ("width share altered",
         r"the width main effect is only $43\%$",
         r"the width main effect is only $44\%$"),
        ("interaction share altered",
         r"interaction at $55\%$",
         r"interaction at $56\%$"),
    ]
    caught = 0
    for label, old, new in defects:
        if src0.count(old) != 1:
            print("SKIP  %-52s anchor appears %d times" % (label, src0.count(old)))
            continue
        io.open(TEX, "w", encoding="utf-8", newline="").write(src0.replace(old, new, 1))
        try:
            ok2, line2 = gate()
        finally:
            io.open(TEX, "w", encoding="utf-8", newline="").write(src0)
        status = "CAUGHT" if not ok2 else "MISSED"
        if not ok2:
            caught += 1
        print("%-6s %-52s %s" % (status, label, line2[:110]))

    after = digest(TEX)
    print("\ncaught %d of %d; restored=%s" % (caught, len(defects), before == after))
    if before != after:
        raise SystemExit("the tree was NOT restored")
    ok3, line3 = gate()
    print("final      : ok=%s" % ok3)
    if not ok3:
        raise SystemExit("the tree is not clean after restore")


if __name__ == "__main__":
    main()