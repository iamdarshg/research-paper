"""Teeth for P18 and P19, attributed by predicate name.

Both sentences are prose ranges over an artefact, so the only convincing proof is:
change one endpoint of the printed range, ask the shipped verifier, and confirm the
objection is the predicate that owns that sentence. Any other objection (or a
non-zero exit for an unrelated reason) does not count.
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
    return sorted(set(re.findall(r"FALSE\s+(P\d+)", out))), r.returncode


def main():
    src0 = io.open(TEX, encoding="utf-8", newline="").read()
    before = sha(TEX)
    fired, rc = gate()
    print("clean: fired=%s rc=%s" % (fired, rc))
    if fired or rc != 0:
        raise SystemExit("clean tree already objects")

    defects = [
        # anchors are single-line RAW source fragments: the sentences wrap, and
        # the probe edits the .tex source, not the flattened text
        ("P18 span low 0.481 -> 0.482", "P18",
         "spanning " + D + "0.481" + D + " to " + D + "0.747" + D,
         "spanning " + D + "0.482" + D + " to " + D + "0.747" + D),
        ("P18 sd high 0.055 -> 0.056", "P18",
         "sd of " + D + "0.028" + D + "--" + D + "0.055" + D,
         "sd of " + D + "0.028" + D + "--" + D + "0.056" + D),
        ("P19 low 0.999 -> 0.998", "P19",
         "volume retention is " + D + "0.999" + D + "--" + D + "1.000" + D,
         "volume retention is " + D + "0.998" + D + "--" + D + "1.000" + D),
        ("P19 high 1.000 -> 1.001", "P19",
         "volume retention is " + D + "0.999" + D + "--" + D + "1.000" + D,
         "volume retention is " + D + "0.999" + D + "--" + D + "1.001" + D),
    ]


    caught = 0
    for label, pred, old, new in defects:
        if src0.count(old) != 1:
            print("SKIP   %-28s anchor %d times" % (label, src0.count(old)))
            continue
        io.open(TEX, "w", encoding="utf-8", newline="").write(src0.replace(old, new, 1))
        try:
            fired2, rc2 = gate()
        finally:
            io.open(TEX, "w", encoding="utf-8", newline="").write(src0)
        hit = pred in fired2
        caught += 1 if hit else 0
        print("%-6s %-28s want=%s fired=%s" % ("CAUGHT" if hit else "MISSED", label, pred, fired2))

    print("\ncaught: %d of %d; restored=%s" % (caught, len(defects), sha(TEX) == before))
    if sha(TEX) != before:
        raise SystemExit("tree not restored")
    fired3, rc3 = gate()
    print("final: fired=%s rc=%s" % (fired3, rc3))
    return 0 if (not fired3 and rc3 == 0 and caught == len(defects)) else 1


if __name__ == "__main__":
    sys.exit(main())