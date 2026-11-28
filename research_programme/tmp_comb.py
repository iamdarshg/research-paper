import json, numpy as np
d0=json.load(open("data/connectivity.json"))
d12=json.load(open("data/connectivity_s12.json"))
rows=[]
for r in d0["rows"]: rows.append(("s0",r))
for r in d12["rows"]: rows.append((["s1","s2"][len([1 for x in rows if x[1]["k"]==r["k"] and x[0]!="s0"])%2],r))
# simpler: tag by seed field
rows=[]
for r in d0["rows"]: rows.append((0,r))
for r in d12["rows"]: rows.append((r["seed"],r))
import collections
agg=collections.defaultdict(lambda: collections.defaultdict(dict))
for seed,r in rows:
    k=r["k"]
    agg[k]["recon"][seed]=r["recon_val"]["frac_single_component"]
    agg[k]["recon_train"][seed]=r["recon_train"]["frac_single_component"]
    for s in ("mean","gauss","raw","white"):
        agg[k][s][seed]=r["gen"][s]["frac_single_component"]
comb={"res":32,"nsamp":d0["nsamp"],"reference":d0["reference"],"rows":[]}
for k in sorted(agg):
    rec={"k":k,"recon_val":{},"recon_train":{},"gen":{}}
    for s in ("recon","recon_train"):
        rec[s]={"frac_single_component":float(np.mean(list(agg[k][s].values()))),"per_seed":agg[k][s]}
    for s in ("mean","gauss","raw","white"):
        rec["gen"][s]={"frac_single_component":float(np.mean(list(agg[k][s].values()))),"per_seed":agg[k][s]}
    comb["rows"].append(rec)
json.dump(comb,open("data/connectivity_all3.json","w"),indent=1)
print("wrote connectivity_all3.json  seeds per k:", [len(agg[k]["recon"]) for k in sorted(agg)])
print()
print(f'{"k":>3s} {"n":>2s} {"recon":>15s} {"gauss":>15s} {"raw":>15s} {"white":>15s}')
for k in sorted(agg):
    cells=[]
    for s in ("recon","gauss","raw","white"):
        a=np.array(list(agg[k][s].values())); cells.append(f"{a.mean():.3f}±{a.std(ddof=1):.3f}")
    print(f"{k:3d} {len(agg[k]['recon']):2d} "+" ".join(f"{c:>15s}" for c in cells))
print()
print("grand means across all 18 clusters:")
for s in ("recon","gauss","raw","white"):
    allv=[v for k in agg for v in agg[k][s].values()]
    print(f"  {s:6s} {np.mean(allv):.3f}  n={len(allv)}")
