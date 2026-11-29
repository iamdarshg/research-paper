"""PROBE B: re-derive numbers from the JSON artefacts and compare with what the .tex prints.

Checks the MAPPING (row/label -> value), not mere string presence.
"""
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
print("1) TABLE 6 (tab_capacity.tex) vs data/capacity_all3.json")
print("=" * 78)
C = L("capacity_all3.json")
cap = {}
for cell in C["cells"]:
    cap[(cell["base"], cell["epochs"])] = cell
tex = open(os.path.join(MAN, "tables", "tab_capacity.tex"), encoding="utf-8").read()
bad = 0
for line in tex.splitlines():
    m = re.match(r"^(\d+) & (\d+) & ([\d.]+) & ([\d.]+) & ([\d.]+) & ([\d.]+) & ([\d.]+) \\\\", line)
    if not m:
        continue
    base, ep = int(m.group(1)), int(m.group(2))
    prm, riou, racc, rsg, osg = (float(m.group(i)) for i in range(3, 8))
    c = cap[(base, ep)]
    row = [("params(M)", prm, c["n_params"] / 1e6),
           ("recon_iou", riou, c["recon_iou_mean"]),
           ("recon_acc", racc, c["recon_acc_mean"]),
           ("recon_single", rsg, c["recon_single_mean"]),
           ("oracle_single", osg, c["oracle_single_mean"])]
    flags = []
    for name, t, a in row:
        ok = abs(t - a) <= (5e-4 if name != "params(M)" else 5e-3)
        if not ok:
            flags.append(f"{name}: tex {t} vs json {a:.6f}")
    print(f"  base={base:>2} ep={ep:>3}  " + ("OK" if not flags else "MISMATCH -> " + "; ".join(flags)))
    bad += bool(flags)
print(f"  rows mismatched: {bad}")

# the prose claim "worst of the six census widths (0.728)"
conn = L("connectivity_all3.json")
print("\n  connectivity_all3.json structure:", list(conn.keys())[:10])


def dig(d, path):
    for k in path:
        d = d[k] if isinstance(d, dict) else d[k]
    return d


# find the per-width oracle means
def walk(o, pre=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, f"{pre}/{k}")
    else:
        yield pre, o


keys = [p for p, _ in walk(conn)][:40]
print("  first paths:", keys[:12])
print(json.dumps(conn, indent=1)[:1500])