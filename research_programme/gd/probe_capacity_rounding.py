"""Make the P14 probe attribute each catch to P14, and drop a non-defect.

Two faults in the first version, both worth recording because they are the same
fault the paper keeps finding in itself:

  1. "CAUGHT" was decided by the verifier's EXIT CODE, so a mutation that tripped
     an unrelated pin (the coverage paragraph recounts tokens, and changing a
     digit changes the count) was scored as P14 catching it. A probe must name
     the check that fired, or it measures nothing.
  2. The "base -> 0.58" case is not a defect. 0.58 is a correct two-decimal
     rounding of 0.576389. The manuscript prints 0.576 so that "0.576 + 0.205"
     visibly closes to the 75-epoch value, which is a presentation choice, not a
     truth claim, and a predicate that rejected 0.58 would be wrong. Dropped.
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


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def gate():
    """Return (clean, [names of predicates that failed])."""
    r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "verify_numbers.py")],
                       cwd=PROG, capture_output=True, text=True)
    out = r.stdout + r.stderr
    fired = re.findall(r"FALSE\s+(P\d+)", out)
    return r.returncode == 0, sorted(set(fired))


def main():
    src0 = io.open(TEX, encoding="utf-8", newline="").read()
    before = sha(TEX)
    ok, fired = gate()
    print("clean  : ok=%s fired=%s" % (ok, fired))
    if not ok:
        raise SystemExit("P14 fails on the clean tree")

    D = chr(36)
    defects = [
        ("abstract recon -> +0.21",
         D + "+0.205" + D + " while moving the oracle", D + "+0.21" + D + " while moving the oracle"),
        ("abstract oracle -> +0.004",
         "moving the oracle by " + D + "+0.003" + D + ",", "moving the oracle by " + D + "+0.004" + D + ","),
        ("body oracle -> +0.004", D + "+0.0035" + D + " while moving reconstruction",
         D + "+0.004" + D + " while moving reconstruction"),
        ("body recon -> +0.21", "moving reconstruction by " + D + "+0.2049" + D,
         "moving reconstruction by " + D + "+0.21" + D),
    ]
    caught = 0
    for label, old, new in defects:
        if src0.count(old) != 1:
            print("SKIP   %-26s anchor %d times" % (label, src0.count(old)))
            continue
        io.open(TEX, "w", encoding="utf-8", newline="").write(src0.replace(old, new, 1))
        try:
            ok2, fired2 = gate()
        finally:
            io.open(TEX, "w", encoding="utf-8", newline="").write(src0)
        by_p14 = "P14" in fired2
        if by_p14:
            caught += 1
        print("%-6s %-26s fired=%s" % ("CAUGHT" if by_p14 else "MISSED", label, fired2))

    after = sha(TEX)
    print("\ncaught by P14: %d of %d; restored=%s"
          % (caught, len(defects), before == after))
    if before != after:
        raise SystemExit("tree not restored")
    ok3, fired3 = gate()
    print("final  : ok=%s fired=%s" % (ok3, fired3))
    return 0 if (ok3 and caught == len(defects)) else 1


if __name__ == "__main__":
    sys.exit(main())