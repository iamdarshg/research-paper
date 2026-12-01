"""Find which column of connectivity_all3.json actually yields Spearman rho = -0.83 vs log2 k.

The manuscript cites that artefact for rho = -0.83 (three-seed census) with endpoints 0.617 to
0.547. Reading recon_val.frac_single_component gives +0.1429, so the cited column must be a
different one -- or the claim is wrong. Enumerate every candidate column and report the rho.
"""
import io
import json
import os

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = json.load(io.open(os.path.join(HERE, "data", "connectivity_all3.json"), encoding="utf-8"))
rows = D["rows"]
ks = np.log2([r["k"] for r in rows])


def leaves(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, path + "/" + str(k))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from leaves(v, path + "[%d]" % i)
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        yield path, float(o)


# Collect only scalar paths present in every row, so a per-row value can be formed.
per_path = {}
for r in rows:
    for p, v in leaves(r):
        per_path.setdefault(p, []).append(v)

print("rows:", len(rows), " k:", [r["k"] for r in rows])
print()
hits = []
for p, vals in per_path.items():
    if len(vals) != len(rows):
        continue
    if len(set(vals)) == 1:
        continue
    rho = spearmanr(ks, vals).correlation
    if rho is None or np.isnan(rho):
        continue
    hits.append((abs(rho + 0.8285714285714286), rho, p, [round(v, 4) for v in vals]))

hits.sort()
print("closest to rho = -0.8286:")
for _, rho, p, vals in hits[:6]:
    print("  %+0.4f  %-52s %s" % (rho, p, vals))

print()
print("any column whose endpoints are 0.617 and 0.547:")
for _, rho, p, vals in hits:
    if abs(max(vals) - 0.617) < 2e-3 or abs(min(vals) - 0.547) < 2e-3:
        print("  %+0.4f  %-52s %s" % (rho, p, vals))