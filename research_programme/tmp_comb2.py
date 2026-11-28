import json, numpy as np
d0=json.load(open("data/connectivity.json"))
d12=json.load(open("data/connectivity_s12.json"))
rows=[(0,r) for r in d0["rows"]]+[(r["seed"],r) for r in d12["rows"]]
import collections
agg=collections.defaultdict(lambda: collections.defaultdict(dict))
for seed,r in rows:
    k=r["k"]
    agg[k]["recon_val"][seed]=r["recon_val"]
    agg[k]["recon_train"][seed]=r["recon_train"]
    for s in ("mean","gauss","raw","white"):
        agg[k][s][seed]=r["gen"][s]
comb={"res":d0["res"],"nsamp":d0["nsamp"],"reference":d0["reference"],
      "seeds":sorted({s for k in agg for s in agg[k]["recon_val"]}),"rows":[]}
for k in sorted(agg):
    rec={"k":k,"seed":None,"gen":{}}
    for a in ("recon_val","recon_train"):
        lst=list(agg[k][a].values())
        rec[a]={kk:float(np.mean([x.get(kk,np.nan) for x in lst]))
                for kk in lst[0] if isinstance(lst[0][kk],(int,float))}
    for s in ("mean","gauss","raw","white"):
        lst=list(agg[k][s].values())
        rec["gen"][s]={kk:float(np.mean([x.get(kk,np.nan) for x in lst]))
                       for kk in lst[0] if isinstance(lst[0][kk],(int,float))}
    comb["rows"].append(rec)
json.dump(comb,open("data/connectivity_all3.json","w"),indent=1)
print("seeds:",comb["seeds"],"rows:",len(comb["rows"]))
print("recon_val has frac_single_component:", "frac_single_component" in comb["rows"][0]["recon_val"])
