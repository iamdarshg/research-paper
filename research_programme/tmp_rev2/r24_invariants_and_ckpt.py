"""Probe I/J: invariants, arm ranges, and 48^3 checkpoint provenance."""
import json, os, glob, numpy as np, torch

ROOT = os.path.join(os.path.dirname(__file__), "..")
D = os.path.join(ROOT, "data")
def J(n): return json.load(open(os.path.join(D, n), encoding="utf-8"))

print("=" * 70)
print("1. topo_yield invariants and arm ranges (data/topo_yield.json)")
ty = J("topo_yield.json")
joint = ty["joint"]
print("n recorded arms:", len(joint))
bad = []
for k, r in joint.items():
    if r["topo_yield"] > r["frac_single"] + 1e-12: bad.append((k, "yield>frac_single", r))
    if r["topo_yield"] > r["distinct_frac"] + 1e-12: bad.append((k, "yield>distinct", r))
print("invariant violations:", len(bad))
df = [r["distinct_frac"] for r in joint.values()]
print("distinct_frac over %d arms: min %.6f max %.6f" % (len(df), min(df), max(df)))
print("  arms with distinct_frac < 0.875:", [(k, round(r["distinct_frac"], 6)) for k, r in joint.items() if r["distinct_frac"] < 0.875])
print("summary block:", json.dumps(ty.get("summary"), indent=1)[:900])

print()
print("=" * 70)
print("2. repair_all.json ranges vs paper Table 5 / section 6.5")
ra = J("repair_all.json")
print("top keys:", list(ra.keys())[:10])
s = json.dumps(ra, indent=1)
print(s[:1500])

print()
print("=" * 70)
print("3. 48^3 checkpoint provenance")
for d in sorted(glob.glob(os.path.join(ROOT, "runs", "res48_*"))):
    ck = os.path.join(d, "model.pt")
    if not os.path.exists(ck):
        ck2 = glob.glob(os.path.join(d, "*.pt"))
        print(os.path.basename(d), "no model.pt; found", [os.path.basename(x) for x in ck2])
        continue
    try:
        obj = torch.load(ck, map_location="cpu", weights_only=False)
    except Exception as e:
        print(os.path.basename(d), "LOAD FAIL", repr(e)[:120]); continue
    meta = {k: obj[k] for k in obj if not hasattr(obj[k], "shape")} if isinstance(obj, dict) else {}
    print(os.path.basename(d), "meta:", meta)