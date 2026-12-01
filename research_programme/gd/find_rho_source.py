"""Find the artefact that records the oracle's rho = -0.83 and its p-value, and recompute both.

The manuscript says the independent three-seed census gives rho = -0.83 with exact permutation
p = 0.033 (asymptotic 0.042, floor 2/720). Enumerating all 720 orderings myself, a two-sided test
against |rho| >= 0.8286 gives 42/720 = 0.0583 and a one-sided test gives 21/720 = 0.0292. Neither
is 0.033, so either the manuscript's rho is not -0.8286 exactly, or the test is defined
differently, or the number is wrong. This script finds the source and settles it.
"""
import glob
import io
import json
import os
import re

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")

for p in sorted(glob.glob(os.path.join(DATA, "*.json"))):
    try:
        raw = io.open(p, encoding="utf-8").read()
    except OSError:
        continue
    if "0.828" not in raw and "0.033" not in raw:
        continue
    d = json.loads(raw)
    hits = []

    def walk(o, path=""):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, path + "/" + str(k))
        elif isinstance(o, list):
            for i, v in enumerate(o):
                walk(v, path + "[%d]" % i)
        else:
            if isinstance(o, (int, float)):
                if abs(abs(float(o)) - 0.8285714285714286) < 5e-3 or abs(float(o) - 0.033) < 5e-4:
                    hits.append((path, o))
            elif isinstance(o, str) and ("permutation" in o.lower() or "rho" in o.lower()):
                if len(o) < 300:
                    hits.append((path, o[:200]))

    walk(d)
    if hits:
        print("==", os.path.basename(p))
        for h in hits[:12]:
            print("   ", h)