"""PROBE B part 3: per-width arm means from connectivity_all3.json (nested 'gen'), and a
hunt for the paper's '0.728 worst of the six census widths'."""
import json
import os

import numpy as np

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PROG, "data")


def L(n):
    return json.load(open(os.path.join(DATA, n)))


A = L("connectivity_all3.json")
print("rows:", len(A["rows"]), "seeds:", A["seeds"], "nsamp:", A["nsamp"])
print(f"{'k':>3} {'seed':>5} " + " ".join(f"{a:>8}" for a in
      ("recon_val", "mean", "gauss", "raw", "white")))
rec = {}
for r in A["rows"]:
    vals = {"recon_val": r["recon_val"]["frac_single_component"]}
    for arm in ("mean", "gauss", "raw", "white"):
        vals[arm] = r["gen"][arm]["frac_single_component"]
    rec.setdefault(r["k"], {}).setdefault(r["seed"], vals)
    print(f"{r['k']:>3} {str(r['seed']):>5} " + " ".join(f"{vals[a]:>8.3f}" for a in vals))

print("\nmean over seeds per width:")
print(f"{'k':>3} {'recon':>8} {'gauss':>8} {'raw':>8} {'white':>8}")
means = {}
for k, d in sorted(rec.items()):
    row = {}
    for arm in ("recon_val", "gauss", "raw", "white"):
        v = [d[s][arm] for s in d]
        row[arm] = float(np.mean(v))
    means[k] = row
    print(f"{k:>3} {row['recon_val']:>8.3f} {row['gauss']:>8.3f} {row['raw']:>8.3f} {row['white']:>8.3f}")

print("\nworst recon_val over the six widths:", min(r["recon_val"] for r in means.values()))
print("worst gauss  over the six widths:", min(r["gauss"] for r in means.values()))
print("best  gauss  over the six widths:", max(r["gauss"] for r in means.values()))
print("all recon_val:", [round(r["recon_val"], 3) for r in means.values()])
print("all gauss    :", [round(r["gauss"], 3) for r in means.values()])

print("\n--- where does 0.728 appear anywhere in data/ ? ---")
import glob  # noqa: E402
for p in glob.glob(os.path.join(DATA, "*.json")):
    t = open(p, encoding="utf-8", errors="replace").read()
    if "0.728" in t or "0.7279" in t:
        print("  hit in", os.path.basename(p))
        i = t.find("0.728")
        print("   ...", t[max(0, i - 200):i + 80].replace("\n", " "))

print("\n--- oracle_ci.json pooled / per-cell (capacity k=16 claim of 0.611?) ---")
O = L("oracle_ci.json")
print("keys:", list(O.keys()))
print(json.dumps({k: O[k] for k in list(O)[:4]}, indent=1)[:1500])