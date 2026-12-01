import json, statistics, itertools

d = json.load(open("data/analysis_results.json"))
out = d["outcomes"]
C = {k: out[k]["C"] for k in out}

target = d["_no_collapse_stats"]["sd_over_same_arms"]
print("target", target)

sets = {
    "gauss+raw+white (54)": [k for k in C if k.split("_")[-1] in ("gauss", "raw", "white")],
    "mean+gauss+raw+white (72)": [k for k in C if k.split("_")[-1] in ("mean", "gauss", "raw", "white")],
    "all 84": list(C),
    "all 66 legit": [k for k in C if not k.endswith("_mean")],
}
for n, ks in sets.items():
    v = [C[k] for k in ks]
    print("%-28s n=%2d sd_pop=%.15f sd_samp=%.15f max=%.9f  %s" % (
        n, len(ks), statistics.pstdev(v), statistics.stdev(v), max(v),
        "MATCH" if abs(statistics.pstdev(v) - target) < 1e-15 else ""))

# brute force over sampler subsets
samplers = ["gauss", "raw", "white", "trunc4", "trunc8", "trunc16", "trunc32"]
best = None
for r in range(1, len(samplers) + 1):
    for combo in itertools.combinations(samplers, r):
        ks = [k for k in C if k.split("_")[-1] in combo]
        if len(ks) < 3:
            continue
        v = [C[k] for k in ks]
        s = statistics.pstdev(v)
        dd = abs(s - target)
        if best is None or dd < best[0]:
            best = (dd, combo, len(ks), s, max(v))
print()
print("best sampler-subset match: d=%.3e combo=%s n=%d sd=%.15f max=%.9f" % best)