import json, statistics, itertools

d = json.load(open("data/analysis_results.json"))
out = d["outcomes"]
keys = sorted(out)

def sam(k):
    return k.split("_")[-1]

iou = {k: out[k]["S_iou"] for k in keys}
C = {k: out[k]["C"] for k in keys}
dist = {k: 1.0 - out[k]["S_dup"] for k in keys}

subsets = {
    "all 84": keys,
    "66 non-mean": [k for k in keys if sam(k) != "mean"],
    "54 gauss+raw+white": [k for k in keys if sam(k) in ("gauss", "raw", "white")],
    "72 non-trunc (mean+gauss+raw+white)": [k for k in keys if sam(k) in ("gauss", "raw", "white", "mean")],
    "72 four main samplers": [k for k in keys if sam(k) in ("gauss", "raw", "white", "mean")],
    "54 + constant(72-18)": [k for k in keys if sam(k) in ("gauss", "raw", "white")],
}
print("=== mean pairwise IoU (S_iou) ranges ===")
for n, ks in subsets.items():
    v = [iou[k] for k in ks]
    lo = min(ks, key=lambda k: iou[k]); hi = max(ks, key=lambda k: iou[k])
    print("%-38s n=%2d min=%.6f (%s) max=%.6f (%s)" % (n, len(ks), min(v), lo, max(v), hi))

print()
print("=== distinct ranges ===")
for n, ks in subsets.items():
    v = [dist[k] for k in ks]
    lo = min(ks, key=lambda k: dist[k]); hi = max(ks, key=lambda k: dist[k])
    print("%-38s n=%2d min=%.6f (%s) max=%.6f (%s)" % (n, len(ks), min(v), lo, max(v), hi))

print()
print("=== per-k mean IoU over the 54 legit, and over 72 ===")
for n, ks in (("54", subsets["54 gauss+raw+white"]), ("72", subsets["72 four main samplers"])):
    for k in (2, 4, 8, 16, 32, 64):
        v = [iou[x] for x in ks if x.startswith("k%d_" % k)]
        print("%s k=%-3d n=%d mean=%.6f min=%.6f max=%.6f" % (n, k, len(v), sum(v)/len(v), min(v), max(v)))
    print()

print("=== RIG saturation claim ===")
dg = d["diagnostics"]
rigs = []
for kk, v in dg.items():
    rig = v.get("RIG")
    sat = v.get("RIG_saturated")
    print("%-8s RIG=%s saturated=%s" % (kk, "nan" if rig is None else ("%.9f" % rig if rig == rig else "nan"), sat))
    if rig is not None and rig == rig:
        rigs.append(rig)
print("n RIG finite", len(rigs), "distinct", sorted(set(round(r, 9) for r in rigs)))
ext = [r for r in rigs if abs(r) < 1e-12 or abs(r - 1.0) < 1e-12]
print("count exactly 0 or 1: %d / %d = %.4f" % (len(ext), len(rigs), len(ext)/len(rigs)))
print("count saturated flag true:", sum(1 for v in dg.values() if v.get("RIG_saturated")))