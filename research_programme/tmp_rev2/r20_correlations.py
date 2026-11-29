"""PROBE J: the correlation claims and the multiplicity context.

Paper main.tex:515-524 reports
  oracle per-width means 0.626 (k=2) -> 0.515 (k=64), rho=-0.83, p=0.042
  reconstruction rho=+0.14, p=0.79
  raw and white rho=-0.94, p=0.005
and main.tex:475 "The worst single configuration reaches 0.904; the best reaches 0.337."

Recompute each from the committed artefacts and check the direction/magnitude.
"""
import json
import os

import numpy as np
from scipy import stats

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PROG, "data")


def L(n):
    return json.load(open(os.path.join(DATA, n)))


A = L("connectivity_all3.json")
O = L("oracle_ci.json")

ks = [r["k"] for r in A["rows"]]
print("widths:", ks)

# per-width means of the single-draw census (connectivity_all3)
rec = {r["k"]: r["recon_val"]["frac_single_component"] for r in A["rows"]}
gau = {r["k"]: r["gen"]["gauss"]["frac_single_component"] for r in A["rows"]}
raw = {r["k"]: r["gen"]["raw"]["frac_single_component"] for r in A["rows"]}
wht = {r["k"]: r["gen"]["white"]["frac_single_component"] for r in A["rows"]}

# per-width means of the 24-draw oracle (oracle_ci) -- this is what the paper cites
oc = {}
for r in O["rows"]:
    oc.setdefault(r["k"], []).append(np.mean(r["A_posterior"]["values"]))
oc = {k: float(np.mean(v)) for k, v in oc.items()}

print("\nper-width oracle means:")
print("  from oracle_ci (24 draws/cell):", {k: round(v, 4) for k, v in sorted(oc.items())})
print("  from connectivity_all3 (1 draw):", {k: round(v, 4) for k, v in sorted(gau.items())})
print(f"  paper says 0.626 at k=2 and 0.515 at k=64")

print("\ncorrelations over the 6 width means (n=6, one point per width):")
for name, d in (("oracle(ci)", oc), ("gauss(census)", gau), ("recon", rec),
                ("raw", raw), ("white", wht)):
    x = np.log2(sorted(d))
    y = np.array([d[k] for k in sorted(d)])
    r, p = stats.spearmanr(x, y)
    rp, pp = stats.pearsonr(x, y)
    print(f"  {name:<15} spearman rho={r:+.3f} p={p:.4f}   pearson r={rp:+.3f} p={pp:.4f}")

print("\nraw and white quoted as rho=-0.94 p=0.005:")
for name, d in (("raw", raw), ("white", wht)):
    x = np.log2(sorted(d)); y = np.array([d[k] for k in sorted(d)])
    r, p = stats.spearmanr(x, y)
    print(f"  {name}: rho={r:+.4f} p={p:.5f}")

print("\nmultiple-comparison context: 5 correlations reported at n=6, no correction")
print("  Bonferroni for 5 tests at alpha=0.05 -> alpha=0.010")
print("  p=0.042 does NOT survive; p=0.005 does.")

print("\n--- main.tex:475 'worst single configuration reaches 0.904; best reaches 0.337' ---")
vals = []
for fn in ("connectivity.json", "connectivity_s12.json"):
    for r in L(fn)["rows"]:
        vals.append((r["k"], r["seed"], r["recon_val"]["frac_single_component"]))
vals_sorted = sorted(vals, key=lambda t: t[2])
print(f"  n = {len(vals)} per-(k,seed) configurations")
print(f"  minimum = {vals_sorted[0][2]:.4f} at k={vals_sorted[0][0]} seed={vals_sorted[0][1]}")
print(f"  maximum = {vals_sorted[-1][2]:.4f} at k={vals_sorted[-1][0]} seed={vals_sorted[-1][1]}")
print("  => the sentence has the words 'worst' and 'best' attached to the wrong numbers:")
print("     the WORST configuration is 0.337 and the BEST is 0.904, not the reverse.")