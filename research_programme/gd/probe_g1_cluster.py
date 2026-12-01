"""Prove the g1-cluster pin can fail against the manuscript's CURRENT wording.

An earlier version of this probe targeted a block I later removed, so it tested nothing. It now
anchors on the resident paragraph produced by gd/sec_gates.py, and asserts each anchor appears
exactly once before mutating it.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.dirname(HERE)
sys.path.insert(0, PROG)

from gd import verify_numbers as V  # noqa: E402

base = V.read_tex_tree()
base_flat = re.sub(r"\s+", " ", base.replace("$", ""))

clean = V.g1_cluster_checks(base_flat)
print("clean complaints:", len(clean))
for c in clean:
    print("   ", c)

MUTATIONS = [
    ("family count 39 -> 40", r"\textbf{39 families}", r"\textbf{40 families}"),
    ("largest family 181 -> 183", r"181 shapes (60.3", r"183 shapes (60.3"),
    ("largest share 60.3 -> 62.0", r"181 shapes (60.3", r"181 shapes (62.0"),
    ("top-three 84.0 -> 80.0", r"and the top three 84.0", r"and the top three 80.0"),
    ("naive interval", r"reads [0.309, 0.418]", r"reads [0.300, 0.420]"),
    ("clustered interval", r"interval of [0.131, 0.444]", r"interval of [0.109, 0.418]"),
    ("width ratio 2.87 -> 1.40", r"which is 2.87 times wider", r"which is 1.40 times wider"),
    ("effective n 36 -> 120", r"worth roughly 36 independent", r"worth roughly 120 independent"),
    ("reintroduce the disclaimer",
     r"We report the naive binomial interval", r"we quote the naive binomial interval"),
]

caught = 0
for label, old, new in MUTATIONS:
    hits = base_flat.count(old)
    if hits != 1:
        print("  SKIP   %-34s anchor appears %d times" % (label, hits))
        continue
    bad = V.g1_cluster_checks(base_flat.replace(old, new, 1))
    if bad:
        caught += 1
        print("  CAUGHT %-33s %s" % (label, bad[0][:74]))
    else:
        print("  MISSED %-33s (pin cannot see this drift)" % label)

print()
print("caught %d/%d" % (caught, len(MUTATIONS)))
print("tree untouched (re-read is byte-identical):", V.read_tex_tree() == base)