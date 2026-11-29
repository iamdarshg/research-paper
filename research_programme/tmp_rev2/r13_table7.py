"""PROBE B part 4: Table 7 (48^3) columns vs census48.json, and the 32^3 recon column
vs connectivity_all3.json.  Also the '0.728' provenance."""
import json
import os
import re

import numpy as np

PROG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(PROG, "data")
MAN = os.path.join(PROG, "manuscript")


def L(n):
    return json.load(open(os.path.join(DATA, n)))


C48 = L("census48.json")
A = L("connectivity_all3.json")

# 32^3 per-width means (rows are already means over the 3 seeds)
rec32 = {}
for r in A["rows"]:
    rec32[r["k"]] = dict(recon=r["recon_val"]["frac_single_component"],
                         oracle=r["gen"]["gauss"]["frac_single_component"],
                         raw=r["gen"]["raw"]["frac_single_component"],
                         white=r["gen"]["white"]["frac_single_component"])

tex = open(os.path.join(MAN, "tables", "tab_res48.tex"), encoding="utf-8").read()
print(f"{'k':>3} | {'tex recon32':>11} {'json':>7} | {'tex or32':>9} {'json':>7} | "
      f"{'tex rec48':>10} {'json':>7} | {'tex or48':>9} {'json':>7} | "
      f"{'tex raw48':>9} {'json':>7} | {'tex wh48':>8} {'json':>7}")
nbad = 0
for line in tex.splitlines():
    m = re.match(r"^(\d+) & ([\d.]+) & ([\d.]+) & ([\d.]+) & ([\d.]+) & ([\d.]+) & ([\d.]+) \\\\", line)
    if not m:
        continue
    k = int(m.group(1))
    v = [float(m.group(i)) for i in range(2, 8)]
    bw = C48["by_width"][str(k)]
    j48 = {"recon": C48["recon_per_width"][str(k)]["mean"],
           "oracle": bw["gauss"]["frac_single_mean"],
           "raw": bw["raw"]["frac_single_mean"],
           "white": bw["white"]["frac_single_mean"]}
    j32 = rec32[k]
    pairs = [("recon32", v[0], j32["recon"]), ("oracle32", v[1], j32["oracle"]),
             ("recon48", v[2], j48["recon"]), ("oracle48", v[3], j48["oracle"]),
             ("raw48", v[4], j48["raw"]), ("white48", v[5], j48["white"])]
    fl = [f"{n}: tex {t} json {a:.4f}" for n, t, a in pairs if abs(t - a) > 5e-4]
    if fl:
        nbad += 1
    print(f"{k:>3} | {v[0]:>11.3f} {j32['recon']:>7.3f} | {v[1]:>9.3f} {j32['oracle']:>7.3f} | "
          f"{v[2]:>10.3f} {j48['recon']:>7.3f} | {v[3]:>9.3f} {j48['oracle']:>7.3f} | "
          f"{v[4]:>9.3f} {j48['raw']:>7.3f} | {v[5]:>8.3f} {j48['white']:>7.3f}")
    if fl:
        print("     MISMATCH:", "; ".join(fl))
print(f"rows mismatched: {nbad}")

print("\n=== Table 7 footer lines ===")
for line in tex.splitlines():
    if "mean" in line.lower() or "oracle" in line and "&" in line and not line[0].isdigit():
        pass
print("\n".join(tex.splitlines()[-8:]))

print("\n=== the 0.728 claim: reconstruct its provenance ===")
O48 = L("oracle_ci_48.json")
print("oracle_ci_48 pooled:", {k: O48.get(k) for k in ("pooled_A", "pooled_B", "per_cell_mean_max")
                              if k in O48})
print("oracle_ci_48 rows(sample):", json.dumps(O48.get("rows", [])[:1], indent=1)[:500])

O32 = L("oracle_ci.json")
print("\noracle_ci pooled_A:", O32["pooled_A"])
print("oracle_ci pooled_B:", O32["pooled_B"])
print("oracle_ci per_cell_mean_max:", O32.get("per_cell_mean_max"))
print("draws per cell:", O32["draws"])

# connectivity.json single-run recon at k=64 seed0 == 0.728
conn = L("connectivity.json")
hit = [(r["k"], r["seed"], r["recon_val"]["frac_single_component"])
       for r in conn.get("rows", []) if abs(r["recon_val"]["frac_single_component"] - 0.728) < 5e-4]
print("\nconnectivity.json rows whose recon_val == 0.728:", hit)
print("connectivity.json gauss frac_single by k:",
      {r["k"]: round(r["gen"]["gauss"]["frac_single_component"], 4) for r in conn.get("rows", [])})