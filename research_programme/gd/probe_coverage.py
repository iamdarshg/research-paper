"""Prove coverage_claim_checks can fail on each of its five figures, and on absence."""
import os
import re
import sys

sys.path.insert(0, ".")
from gd import verify_numbers as V

raw = V.read_tex_tree()
body = "\n".join("" if ln.lstrip().startswith("%") else V.strip_comment(ln)
                 for ln in raw.splitlines())
base = re.sub(r"\s+", " ", body.replace("$", ""))

clean = V.coverage_claim_checks(base)
print("clean complaints:", len(clean))
for c in clean:
    print("   ", c)

MUT = [
    ("pin count 124 -> 118", "rereads 124 reported values", "rereads 118 reported values"),
    ("denominator 603 -> 600", "contains 603 distinct decimal tokens",
     "contains 600 distinct decimal tokens"),
    ("covered 94 -> 90", "pin set covers 94", "pin set covers 90"),
    ("all-text pct 15.6 -> 25.0", "pin set covers 94 (15.6", "pin set covers 94 (25.0"),
    ("prose denominator 376 -> 400", "94 of 376", "94 of 400"),
    ("prose pct 25.0 -> 30.0", "94 of 376 (25.0", "94 of 376 (30.0"),
    ("paragraph deleted", "rereads ", "REWRITTEN "),
]

caught = 0
for label, old, new in MUT:
    if base.count(old) != 1:
        print("  SKIP   %-32s anchor appears %d times" % (label, base.count(old)))
        continue
    out = V.coverage_claim_checks(base.replace(old, new, 1))
    if out:
        caught += 1
        print("  CAUGHT %-31s %s" % (label, out[0][:72]))
    else:
        print("  MISSED %-31s (pin cannot see this drift)" % label)

print("\ncaught %d/%d" % (caught, len(MUT)))
print("tree untouched:", V.read_tex_tree() == raw)