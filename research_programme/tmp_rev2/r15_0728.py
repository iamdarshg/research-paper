"""PROBE B: what is the '0.728 worst of the six census widths'?

Collect EVERY reconstruction frac_single value in the committed artefacts (per (k,seed)),
and every per-width summary, then test the paper's sentence
    "the largest oracle value anywhere in the grid (0.611) is still below the *worst* of the
     six census widths (0.728)"
under each candidate reading of "census widths".
"""
import glob
import json
import os

import numpy as np

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PROG, "data")


def L(n):
    return json.load(open(os.path.join(DATA, n)))


print("=== per (k,seed) reconstruction frac_single from every artefact that has it ===")
rows = []
for fn in ("connectivity.json", "connectivity_s12.json", "connectivity_all3.json"):
    p = os.path.join(DATA, fn)
    if not os.path.exists(p):
        continue
    A = L(fn)
    print(f"\n{fn}: res={A.get('res')} seeds={A.get('seeds')} nrows={len(A.get('rows', []))}")
    for r in A.get("rows", []):
        rv = r.get("recon_val", {}).get("frac_single_component")
        if rv is None:
            continue
        rows.append((fn, r.get("k"), r.get("seed"), rv))
        print(f"   k={r.get('k'):>3} seed={str(r.get('seed')):>5} recon_val={rv:.4f} "
              f"gauss={r['gen']['gauss']['frac_single_component']:.4f}")

print("\n=== all per-(k,seed) recon values, sorted ===")
vals = sorted(v for _, _, _, v in rows)
print([round(v, 4) for v in vals])
print(f"min {min(vals):.4f}  max {max(vals):.4f}  n {len(vals)}")

print("\n=== capacity_all3 per-(base,epochs,seed) recon_single ===")
C = L("capacity_all3.json")
cv = []
for c in C["cells"]:
    for s, d in c["seed"].items():
        cv.append(d["recon_single"])
print(f"n={len(cv)} min={min(cv):.4f} max={max(cv):.4f}")
print("count below 0.611:", sum(v < 0.611 for v in cv), "of", len(cv))

print("\n=== so is the paper's sentence true? ===")
print("  claim: max oracle (0.611) < worst census-width reconstruction (0.728)")
print(f"  worst census-width MEAN reconstruction (Table 1) = 0.516  -> 0.611 > 0.516, claim FALSE")
print(f"  worst census-width reconstruction over ALL (k,seed) = {min(vals):.4f} -> claim FALSE")
print(f"  where does 0.728 come from? connectivity.json k=64 seed=0 recon_val = "
      f"{[v for f, k, s, v in rows if abs(v-0.728) < 5e-4]}")

print("\n=== does 0.728 appear in any committed artefact with that label? ===")
for p in glob.glob(os.path.join(DATA, "*.json")):
    t = open(p, encoding="utf-8", errors="replace").read()
    if "0.7280385078219013" in t:
        print("  exact 0.7280385078219013 in", os.path.basename(p))