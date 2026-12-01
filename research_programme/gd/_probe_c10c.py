import json

d = json.load(open("data/analysis_results.json"))
out = d["outcomes"]
print("n outcome keys", len(out))
keys = sorted(out.keys())
print("sample keys", keys[:6])

# distinct = 1 - S_dup
legit = [k for k in keys if not k.endswith("_mean")]
print("n legitimate", len(legit), "n total", len(keys))

dist = {k: 1.0 - out[k]["S_dup"] for k in keys}
iou = {k: out[k]["S_iou"] for k in keys}
C = {k: out[k]["C"] for k in keys}

dl = [dist[k] for k in legit]
il = [iou[k] for k in legit]
Cl = [C[k] for k in legit]
print()
print("legit distinct: min=%.9f (%s)  max=%.9f (%s)" % (
    min(dl), min(legit, key=lambda k: dist[k]), max(dl), max(legit, key=lambda k: dist[k])))
print("legit iou     : min=%.9f (%s)  max=%.9f (%s)" % (
    min(il), min(legit, key=lambda k: iou[k]), max(il), max(legit, key=lambda k: iou[k])))
print("legit C       : min=%.9f  max=%.9f (%s)" % (min(Cl), max(Cl), max(legit, key=lambda k: C[k])))
print("all   C       : max=%.9f (%s)" % (max(C.values()), max(C, key=lambda k: C[k])))
print("constant-arm C values:", sorted(set(round(C[k], 6) for k in keys if k.endswith("_mean"))))
print("constant-arm distinct:", sorted(set(round(dist[k], 6) for k in keys if k.endswith("_mean"))))
print("constant-arm iou     :", sorted(set(round(iou[k], 6) for k in keys if k.endswith("_mean"))))

import statistics
print()
print("sd of all 54 C values = %.9f" % statistics.pstdev(list(C.values())))
print("sd of 54 C values (sample) = %.9f" % statistics.stdev(list(C.values())))
d_ = d["_no_collapse_stats"]
print("declared:", d_)

# where does 0.875 come from?
hits = [k for k in legit if abs(dist[k] - 0.875) < 1e-6]
print()
print("arms with distinct == 0.875:", hits)
lo = sorted(legit, key=lambda k: dist[k])[:6]
print("lowest 6 legit distinct:", [(k, round(dist[k], 6)) for k in lo])