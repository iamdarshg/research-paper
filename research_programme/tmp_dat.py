import json,os
for fn in ("analysis_results.json","topo_stats.json","robustness.json","blindness.json"):
    p=os.path.join("data",fn)
    if not os.path.exists(p): print(fn,"MISSING"); continue
    d=json.load(open(p))
    print("==",fn,"==",list(d.keys())[:14] if isinstance(d,dict) else type(d))
