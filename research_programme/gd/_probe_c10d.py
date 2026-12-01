import json, statistics

d = json.load(open("data/analysis_results.json"))
out = d["outcomes"]
keys = sorted(out.keys())

# classify sampler suffix
samp = {}
for k in keys:
    s = k.split("_")[-1]
    samp.setdefault(s, []).append(k)
print("samplers:", {s: len(v) for s, v in samp.items()})

C = {k: out[k]["C"] for k in keys}
legit = [k for k in keys if not k.endswith("_mean")]
print("n legit", len(legit))

# candidate subsets whose sd matches 0.0029730474962731037
target = d["_no_collapse_stats"]["sd_over_same_arms"]
print("target sd", target)

def sd(vals):
    return statistics.pstdev(vals)

cands = {
    "all legit": legit,
}
for s in samp:
    if s != "mean":
        cands["legit minus " + s] = [k for k in legit if not k.endswith("_" + s)]
        cands["only " + s] = [k for k in keys if k.endswith("_" + s)]

print()
for name, ks in cands.items():
    if len(ks) < 3:
        continue
    vals = [C[k] for k in ks]
    print("%-22s n=%2d sd=%.12f  max=%.9f  %s" % (
        name, len(ks), sd(vals), max(vals), "MATCH" if abs(sd(vals) - target) < 1e-12 else ""))

# also only primary white
for name, ks in (("white only", [k for k in keys if k.endswith("_white")]),
                 ("white+raw+trunc?", [])):
    if ks:
        vals = [C[k] for k in ks]
        print("%-22s n=%2d sd=%.12f max=%.9f" % (name, len(ks), sd(vals), max(vals)))

print()
print("sd_primary_only declared:", d["_no_collapse_stats"]["sd_primary_only"])
w = [k for k in keys if k.endswith("_white")]
print("white n=%d sd_pop=%.12f sd_samp=%.12f" % (len(w), statistics.pstdev([C[k] for k in w]),
                                                 statistics.stdev([C[k] for k in w])))
print("all 84 C sd_pop=%.6f" % statistics.pstdev(list(C.values())))