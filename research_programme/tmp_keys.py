import json
d=json.load(open("data/topo_stats.json"))
print("TOP KEYS:", list(d.keys()))
for k in d:
    v=d[k]
    if isinstance(v,dict):
        print("\n==",k,"==", list(v.keys())[:25])
