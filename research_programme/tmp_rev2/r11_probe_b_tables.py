"""PROBE B part 2: Table 1/Table 7 per-width values, and the '0.728' census-width claim."""
import json
import os
import re

import numpy as np

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PROG, "data")
MAN = os.path.join(PROG, "manuscript")


def L(n):
    return json.load(open(os.path.join(DATA, n)))


print("=" * 78)
print("connectivity_all3.json rows -> per width recon/gauss/raw/white")
print("=" * 78)
A = L("connectivity_all3.json")
print("res", A["res"], "nsamp", A["nsamp"], "seeds", A["seeds"], "nrows", len(A["rows"]))
r0 = A["rows"][0]
print("row keys:", list(r0.keys()))
print(json.dumps(r0, indent=1)[:900])

by_w = {}
for r in A["rows"]:
    k = r.get("k", r.get("width"))
    for arm in ("recon", "gauss", "raw", "white"):
        if arm in r and isinstance(r[arm], dict):
            v = r[arm].get("frac_single", r[arm].get("frac_single_component"))
        else:
            v = r.get(f"{arm}_frac_single")
        by_w.setdefault((k, arm), []).append(v)
print("\nper width means:")
print(f"{'k':>3} {'recon':>8} {'gauss':>8} {'raw':>8} {'white':>8} {'n':>3}")
for k in sorted({kk for kk, _ in by_w}):
    row = []
    for arm in ("recon", "gauss", "raw", "white"):
        vals = [v for v in by_w.get((k, arm), []) if v is not None]
        row.append(np.mean(vals) if vals else float("nan"))
    n = len(by_w.get((k, "recon"), []))
    print(f"{k:>3} {row[0]:>8.3f} {row[1]:>8.3f} {row[2]:>8.3f} {row[3]:>8.3f} {n:>3}")

recon_min = min(np.mean([v for v in by_w[(k, 'recon')] if v is not None])
                for k in {kk for kk, _ in by_w})
gauss_min = min(np.mean([v for v in by_w[(k, 'gauss')] if v is not None])
                for k in {kk for kk, _ in by_w})
print(f"\nworst recon across six census widths = {recon_min:.4f}")
print(f"worst gauss across six census widths = {gauss_min:.4f}")

print("\n" + "=" * 78)
print("Search main.tex for 0.728 and the census-width sentence")
print("=" * 78)
t = open(os.path.join(MAN, "main.tex"), encoding="utf-8").read()
for m in re.finditer(r"0\.728|worst\}?\s*of the six census|worst of the six", t):
    a = max(0, m.start() - 350); b = min(len(t), m.end() + 250)
    print("...", t[a:b].replace("\n", " "), "\n")

print("=" * 78)
print("Table 7 (tab_res48) vs census48.json / oracle_ci_48.json")
print("=" * 78)
print(open(os.path.join(MAN, "tables", "tab_res48.tex"), encoding="utf-8").read()
      if os.path.exists(os.path.join(MAN, "tables", "tab_res48.tex")) else "no tab_res48.tex")
C48 = L("census48.json")
print("\ncensus48 recon_per_width:", json.dumps(C48["recon_per_width"], indent=0))
print("census48 pooled:", json.dumps(C48["pooled"], indent=0)[:600])
print("census48 vs_32:", json.dumps(C48["vs_32"], indent=0)[:800])
O48 = L("oracle_ci_48.json")
print("\noracle_ci_48 top keys:", list(O48.keys()))
print(json.dumps(O48, indent=1)[:1200])