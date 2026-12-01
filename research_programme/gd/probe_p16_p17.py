"""Teeth for P16 and P17: each must catch its own defect, by name.

Same discipline as the other probes: a catch is credited only when the named
predicate is what objected, not when some unrelated pin notices the edit (the
coverage paragraph recounts decimal tokens, so almost any digit change trips it).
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
        # the two numbers share ONE math group: $0.570 \pm 0.067$
        ("P16 spread 0.067 -> 0.068", "P16",
         D + "0.570 " + chr(92) + "pm 0.067" + D + " over 432",
         D + "0.570 " + chr(92) + "pm 0.068" + D + " over 432"),
        # "reaches $0.570 \pm 0.067$" occurs twice (abstract and results body);
        # the trailing clause distinguishes them
        ("P16 mean 0.570 -> 0.571", "P16",
         "reaches " + D + "0.570 " + chr(92) + "pm 0.067" + D + " over 432",
         "reaches " + D + "0.571 " + chr(92) + "pm 0.067" + D + " over 432"),
        # the repair sentence appears twice (abstract and discussion), so the
        # anchor carries the disambiguating word "repairs" vs "restores"
        ("P17 low 0.96 -> 0.95", "P17",
         "projection repairs arm-mean connectivity to " + D + "0.96" + D,
         "projection repairs arm-mean connectivity to " + D + "0.95" + D),
        ("P17 worst 0.91 -> 0.90", "P17",
         "projection repairs arm-mean connectivity to " + D + "0.96" + D + "--" + D + "1.00" + D
         + " (worst single cell " + D + "0.91" + D + ")",
         "projection repairs arm-mean connectivity to " + D + "0.96" + D + "--" + D + "1.00" + D
         + " (worst single cell " + D + "0.90" + D + ")"),
    ]

    caught = 0
    for label, pred, old, new in defects:
        if src0.count(old) != 1:
            print("SKIP   %-28s anchor %d times" % (label, src0.count(old)))
            continue
        io.open(TEX, "w", encoding="utf-8", newline="").write(src0.replace(old, new, 1))
        try:
            ok2, fired2 = gate()
        finally:
            io.open(TEX, "w", encoding="utf-8", newline="").write(src0)
        hit = pred in fired2
        caught += 1 if hit else 0
        print("%-6s %-28s want=%s fired=%s" % ("CAUGHT" if hit else "MISSED", label, pred, fired2))

    after = sha(TEX)
    print("\ncaught: %d of %d; restored=%s" % (caught, len(defects), before == after))
    if before != after:
        raise SystemExit("tree not restored")
    ok3, fired3 = gate()
    print("final  : ok=%s fired=%s" % (ok3, fired3))
    return 0 if (ok3 and caught == len(defects)) else 1


if __name__ == "__main__":
    sys.exit(main())