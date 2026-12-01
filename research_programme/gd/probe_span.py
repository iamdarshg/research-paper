"""Teeth for P15: show it can fail, one defect at a time.

The first version of this probe counted "did the build exit non-zero" as a catch,
which credits P15 for objections raised by the coverage paragraph. Here each
mutation is attributed to P15 by name, and the tree is restored and re-verified
from a sha256-checked copy so a leak cannot masquerade as a pass.
"""
import hashlib
import io
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
TEX = os.path.join(PROG, "manuscript", "main.tex")
D = chr(36)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def gate():
    r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "verify_numbers.py")],
                       cwd=PROG, capture_output=True, text=True)
    out = r.stdout + r.stderr
    return r.returncode == 0, sorted(set(re.findall(r"FALSE\s+(P\d+)", out)))


def main():
    src0 = io.open(TEX, encoding="utf-8", newline="").read()
    before = sha(TEX)
    ok, fired = gate()
    print("clean  : ok=%s fired=%s" % (ok, fired))
    if not ok:
        raise SystemExit("clean tree already fails")

    defects = [
        ("18-cell low 0.34 -> 0.35", "cells spans " + D + "0.34" + D + "--", "cells spans " + D + "0.35" + D + "--"),
        ("18-cell high 0.90 -> 0.91", "--" + D + "0.90" + D + ".", "--" + D + "0.91" + D + "."),
        ("6-width low 0.52 -> 0.53", "only " + D + "0.52" + D + "--", "only " + D + "0.53" + D + "--"),
        ("6-width high 0.85 -> 0.86", "--" + D + "0.85" + D + " of cases", "--" + D + "0.86" + D + " of cases"),
    ]

    caught = 0
    for label, old, new in defects:
        if src0.count(old) != 1:
            print("SKIP   %-28s anchor %d times" % (label, src0.count(old)))
            continue
        io.open(TEX, "w", encoding="utf-8", newline="").write(src0.replace(old, new, 1))
        try:
            ok2, fired2 = gate()
        finally:
            io.open(TEX, "w", encoding="utf-8", newline="").write(src0)
        hit = "P15" in fired2
        caught += 1 if hit else 0
        print("%-6s %-28s fired=%s" % ("CAUGHT" if hit else "MISSED", label, fired2))

    after = sha(TEX)
    print("\ncaught by P15: %d of %d; restored=%s" % (caught, len(defects), before == after))
    if before != after:
        raise SystemExit("tree not restored")
    ok3, fired3 = gate()
    print("final  : ok=%s fired=%s" % (ok3, fired3))
    return 0 if (ok3 and caught == len(defects)) else 1


if __name__ == "__main__":
    sys.exit(main())