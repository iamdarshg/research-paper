"""Compare the 6-cluster bootstrap (seed 0 only) against the 18-cell bootstrap.

rev-stat's finding: topo_stats.json reports n_clusters=6, seeds=[0], but the
Limitations section says "the eighteen (width,seed) configurations are the
resampling unit for every interval we report". Those cannot both be true.

Now that data/connectivity_s12.json exists (seeds 1 and 2, written 28-11), the
18 cells are available. This script measures how much the intervals move, so the
paper's numbers can be replaced rather than annotated.
"""
import json
import os
import numpy as np

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
BOOT_B = 2000
BOOT_SEED = 20261130
MIN_CLUSTERS = 4


def cluster_bootstrap_mean(vals, B=BOOT_B, seed=BOOT_SEED):
    v = np.asarray(vals, dtype=float)
    n = len(v)
    if n < MIN_CLUSTERS:
        return {"n_clusters": n, "mean": float(v.mean()) if n else float("nan"),
                "ci95": None}
    rng = np.random.default_rng(seed)
    boots = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        boots[b] = v[idx].mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n_clusters": n, "mean": float(v.mean()),
            "ci95": [float(lo), float(hi)],
            "boot_sd": float(boots.std(ddof=1))}


def rows_of(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["rows"]


s0 = rows_of(os.path.join(DATA, "connectivity.json"))
s12 = rows_of(os.path.join(DATA, "connectivity_s12.json"))
cells = s0 + s12

print("seed-0 rows: %d   seeds-1,2 rows: %d   total cells: %d"
      % (len(s0), len(s12), len(cells)))
print("seeds present:", sorted({r["seed"] for r in cells}))
print("widths:", sorted({r["k"] for r in cells}))
assert len(cells) == 18, "expected 18 (width,seed) cells, got %d" % len(cells)

# corpus reference: both files carry it
with open(os.path.join(DATA, "connectivity.json"), encoding="utf-8") as fh:
    ref = json.load(fh)["reference"]["corpus_val"]["frac_single_component"]
print("corpus frac_single (reference):", ref)

ARMS = ("mean", "gauss", "raw", "white")


def arm_vals(rows, arm):
    out = []
    for r in rows:
        if arm == "recon":
            out.append(r["recon_val"]["frac_single_component"])
        elif arm in r.get("gen", {}):
            out.append(r["gen"][arm]["frac_single_component"])
    return out


print("\n%-6s %-22s %-22s %s" % ("arm", "6 clusters (seed 0)", "18 cells", "width of CI change"))
print("-" * 96)
report = {}
for arm in ("recon",) + ARMS:
    v6 = arm_vals(s0, arm)
    v18 = arm_vals(cells, arm)
    b6 = cluster_bootstrap_mean([ref - x for x in v6])
    b18 = cluster_bootstrap_mean([ref - x for x in v18])
    w6 = (b6["ci95"][1] - b6["ci95"][0]) if b6["ci95"] else float("nan")
    w18 = (b18["ci95"][1] - b18["ci95"][0]) if b18["ci95"] else float("nan")
    report[arm] = {"six": b6, "eighteen": b18,
                   "width_six": w6, "width_eighteen": w18}
    print("%-6s %6.3f [%.3f,%.3f] w=%.3f  %6.3f [%.3f,%.3f] w=%.3f   x%.2f"
          % (arm, b6["mean"], b6["ci95"][0], b6["ci95"][1], w6,
             b18["mean"], b18["ci95"][0], b18["ci95"][1], w18,
             w18 / w6 if w6 else float("nan")))

print("\n=== does the oracle-vs-corpus interval still exclude zero? ===")
g = report["gauss"]["eighteen"]
print("gauss deficit 18 cells: %.4f [%.4f, %.4f]  excludes zero: %s"
      % (g["mean"], g["ci95"][0], g["ci95"][1],
         g["ci95"][0] > 0 or g["ci95"][1] < 0))

print("\n=== paired contrast gauss-minus-white, the checkpoint as its own control ===")
for label, rows in (("6 clusters", s0), ("18 cells", cells)):
    diffs = []
    for r in rows:
        ga = r["gen"].get("gauss")
        wh = r["gen"].get("white")
        if ga and wh:
            diffs.append(ga["frac_single_component"] - wh["frac_single_component"])
    b = cluster_bootstrap_mean(diffs)
    print("  %-12s n=%d mean %+.4f [%+.4f, %+.4f]"
          % (label, b["n_clusters"], b["mean"], b["ci95"][0], b["ci95"][1]))

print("\n=== per-width spread: is the 6-cluster CI understating seed noise? ===")
for arm in ("recon", "gauss", "white"):
    by_k = {}
    for r in cells:
        v = (r["recon_val"]["frac_single_component"] if arm == "recon"
             else r["gen"][arm]["frac_single_component"])
        by_k.setdefault(r["k"], []).append(v)
    wid = {k: (min(v), max(v), np.mean(v)) for k, v in sorted(by_k.items())}
    print("  %-6s per-width min/max/mean:" % arm)
    for k, (lo, hi, mu) in wid.items():
        print("      k=%-3d %.3f..%.3f  mean %.3f  seed spread %.3f" % (k, lo, hi, mu, hi - lo))

out = os.path.join(DATA, "cell_vs_cluster_bootstrap.json")
with open(out, "w", encoding="utf-8") as fh:
    json.dump({"provenance": {
        "why": "rev-stat: topo_stats.json bootstraps 6 rows (seed 0 only) while the "
               "Limitations section claims the 18 (width,seed) cells are the unit",
        "sources": ["data/connectivity.json", "data/connectivity_s12.json"],
        "B": BOOT_B, "seed": BOOT_SEED,
        "corpus_ref": ref, "n_cells": len(cells)},
        "comparison": report}, fh, indent=1)
print("\nwrote", out)