import json

d = json.load(open("data/analysis_results.json"))
k0 = "k2_s0"
print("diagnostics[k2_s0] keys:", list(d["diagnostics"][k0].keys()))
print(json.dumps(d["diagnostics"][k0], indent=1)[:2500])
print()
print("=== top-level 'outcomes' ===")
print(json.dumps(d["outcomes"], indent=1)[:1500])
print()
print("=== 'primary' ===")
print(json.dumps(d["primary"], indent=1)[:2000])