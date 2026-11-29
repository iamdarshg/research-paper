"""PROBE B/J (corrected): rebuild the 18 clusters properly.

connectivity_all3.json already stores the THREE-SEED MEAN per width (rows have seed=null and
its k=2 value equals (0.8953+0.4501+0.9037)/3).  So the 18 individual clusters are
connectivity.json (seed 0) + connectivity_s12.json (seeds 1,2).  An earlier version of this
script mixed the mean in as if it were seed 0; that was wrong and is fixed here.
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
s12 = L("connectivity_s12.json")
c0 = L("connectivity.json")
per = {}
for r in c0["rows"]:
    per.setdefault(r["k"], {})[0] = r["recon_val"]["frac_single_component"]
for r in s12["rows"]:
    per.setdefault(r["k"], {})[r["seed"]] = r["recon_val"]["frac_single_component"]

print(f"{'k':>3}  seeds (0,1,2)                      mean     spread   all3-mean  match")
ok = True
for k in sorted(per):
    v = np.array([per[k][s] for s in sorted(per[k])])
    m = A["rows"][[r["k"] for r in A["rows"]].index(k)]["recon_val"]["frac_single_component"]
    same = abs(v.mean() - m) < 5e-4
    ok &= same
    print(f"{k:>3}  {np.round(v, 4)}  {v.mean():.4f}  {v.max()-v.min():.4f}  "
          f"{m:.4f}     {'OK' if same else 'NO'}")
print("all3 == mean of the three seeds at every width:", ok)

allv = np.concatenate([np.array([per[k][s] for s in sorted(per[k])]) for k in sorted(per)])
means = {k: float(np.mean([per[k][s] for s in sorted(per[k])])) for k in per}
print(f"\nmean over all 18 clusters = {allv.mean():.4f}   <- paper: 0.655")
print(f"worst cluster = {allv.min():.4f} (k={min(per, key=lambda k: min(per[k].values()))})"
      f"   best = {allv.max():.4f}   <- paper: 'worst 0.904; best 0.337'")
print(f"range of the six 3-seed means = {max(means.values())-min(means.values()):.4f}"
      f"   <- paper: 0.34")
print(f"spread at k=2 = {np.ptp([per[2][s] for s in sorted(per[2])]):.4f} (paper 0.454)")
print(f"spread at k=4 = {np.ptp([per[4][s] for s in sorted(per[4])]):.4f} (paper 0.562)")

grand = allv.mean()
ss_b = sum(3 * (means[k] - grand) ** 2 for k in means)
ss_w = sum(((np.array([per[k][s] for s in sorted(per[k])]) - means[k]) ** 2).sum()
           for k in means)
print(f"\nfrac of variance WITHIN width = {ss_w/(ss_b+ss_w):.4f}   <- paper: 57%")

print("\n" + "=" * 78)
print("PROVENANCE MIX: 'decline from 0.626 at k=2 to 0.515 at k=64 (rho=-0.83, p=0.042)'")
print("=" * 78)
O = L("oracle_ci.json")
oc = {}
for r in O["rows"]:
    oc.setdefault(r["k"], []).append(float(np.mean(r["A_posterior"]["values"])))
oc = {k: float(np.mean(v)) for k, v in oc.items()}
census_gauss = {r["k"]: r["gen"]["gauss"]["frac_single_component"] for r in A["rows"]}
print("oracle_ci per-width means:", {k: round(oc[k], 4) for k in sorted(oc)})
print("census gauss per-width   :", {k: round(census_gauss[k], 4) for k in sorted(census_gauss)})
for nm, d in (("oracle_ci", oc), ("census_gauss", census_gauss)):
    x = np.log2(sorted(d)); y = np.array([d[k] for k in sorted(d)])
    r, p = stats.spearmanr(x, y)
    print(f"  {nm:<13} k=2 {y[0]:.4f}  k=64 {y[-1]:.4f}  rho {r:+.4f}  p {p:.4f}")
print("\nThe printed endpoints 0.626/0.515 belong to oracle_ci;")
print("the printed rho=-0.83/p=0.042 belongs to census_gauss. No single artefact gives both.")