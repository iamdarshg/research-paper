import json
d = json.load(open("data/topo_yield.json"))
print(json.dumps(d["joint"], indent=1)[:2500])
print("=== summary ===")
print(json.dumps(d["summary"], indent=1)[:2500])
print("=== invariants ===")
print(json.dumps(d["invariants"], indent=1)[:1200])
print("=== record_vs_archive ===")
print(json.dumps(d["record_vs_archive"], indent=1)[:1200])
