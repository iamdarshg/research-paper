import json

d = json.load(open("data/analysis_results.json"))
print("meta:", json.dumps(d["meta"])[:800])
print()
print("_no_collapse:", json.dumps(d["_no_collapse"])[:2000])
print()
print("_no_collapse_stats:", json.dumps(d["_no_collapse_stats"])[:2000])
print()
print("top keys of diagnostics:", list(d["diagnostics"].keys())[:30])

f = json.load(open("data/dist_fidelity.json"))
print()
print("dist_fidelity type", type(f).__name__, "len", len(f))
print(json.dumps(f, indent=1)[:3000])