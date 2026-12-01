import json, statistics

d = json.load(open("data/analysis_results.json"))
out = d["outcomes"]
keys = sorted(out)

def parse(k):
    kk, s, a = k.split("_")
    return int(kk[1:]), int(s[1:]), a

iou = {k: out[k]["S_iou"] for k in keys}
dist = {k: 1.0 - out[k]["S_dup"] for k in keys}
C = {k: out[k]["C"] for k in keys}

legit = [k for k in keys if parse(k)[2] in ("gauss", "raw", "white")]

print("== seed-0 ONLY, legit ==")
s0 = [k for k in legit if parse(k)[1] == 0]
print("n", len(s0))
print("distinct min=%.6f (%s) max=%.6f (%s)" % (min(dist[k] for k in s0),
      min(s0, key=lambda k: dist[k]), max(dist[k] for k in s0), max(s0, key=lambda k: dist[k])))
print("iou      min=%.6f (%s) max=%.6f (%s)" % (min(iou[k] for k in s0),
      min(s0, key=lambda k: iou[k]), max(iou[k] for k in s0), max(s0, key=lambda k: iou[k])))
print("C        max=%.9f sd=%.9f" % (max(C[k] for k in s0), statistics.pstdev([C[k] for k in s0])))

print()
print("== hunting 0.074 and 0.242 ==")
cands = {}
# per (k,arm) mean over seeds
percell = {}
for k in legit:
    kk, s, a = parse(k)
    percell.setdefault((kk, a), []).append(iou[k])
cellmeans = {c: sum(v) / len(v) for c, v in percell.items()}
print("cellmean iou (18 cells): min=%.6f (%s) max=%.6f (%s)" % (
    min(cellmeans.values()), min(cellmeans, key=cellmeans.get),
    max(cellmeans.values()), max(cellmeans, key=cellmeans.get)))
print("sorted cellmeans:", ["%.4f" % cellmeans[c] for c in sorted(cellmeans)])

# per-k mean over arms and seeds
perk = {}
for k in legit:
    perk.setdefault(parse(k)[0], []).append(iou[k])
perkmean = {k: sum(v) / len(v) for k, v in perk.items()}
print("per-k mean iou:", {k: round(v, 6) for k, v in sorted(perkmean.items())})
print("per-k min=%.6f max=%.6f" % (min(perkmean.values()), max(perkmean.values())))

# per-k mean over cells (same thing). Try distinct per-k
perkd = {}
for k in legit:
    perkd.setdefault(parse(k)[0], []).append(dist[k])
print("per-k mean distinct:", {k: round(sum(v)/len(v), 6) for k, v in sorted(perkd.items())})

# median over 54
print("median iou over 54 = %.6f" % statistics.median([iou[k] for k in legit]))
print("median distinct over 54 = %.6f" % statistics.median([dist[k] for k in legit]))

# min/max excluding white?
for excl in ("gauss", "raw", "white"):
    sub = [k for k in legit if parse(k)[2] != excl]
    print("excl %-6s n=%2d iou min=%.6f max=%.6f | dist min=%.6f max=%.6f" % (
        excl, len(sub), min(iou[k] for k in sub), max(iou[k] for k in sub),
        min(dist[k] for k in sub), max(dist[k] for k in sub)))

# only gauss
for only in ("gauss", "raw", "white"):
    sub = [k for k in legit if parse(k)[2] == only]
    print("only %-6s n=%2d iou min=%.6f max=%.6f | dist min=%.6f max=%.6f" % (
        only, len(sub), min(iou[k] for k in sub), max(iou[k] for k in sub),
        min(dist[k] for k in sub), max(dist[k] for k in sub)))