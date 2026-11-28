import json, numpy as np, collections
d0=json.load(open("data/connectivity.json")); d12=json.load(open("data/connectivity_s12.json"))
rows=[(0,r) for r in d0["rows"]]+[(r["seed"],r) for r in d12["rows"]]
g=[]; rw=[]; wh=[]; rc=[]
for seed,r in rows:
    g.append(r["gen"]["gauss"]["frac_single_component"])
    rw.append(r["gen"]["raw"]["frac_single_component"])
    wh.append(r["gen"]["white"]["frac_single_component"])
    rc.append(r["recon_val"]["frac_single_component"])
print("n clusters:",len(g))
for nm,a in [("gauss",g),("raw",rw),("white",wh),("recon",rc)]:
    a=np.array(a)
    print(f"{nm:6s} mean {a.mean():.3f}  min {a.min():.3f}  max {a.max():.3f}  sd {a.std(ddof=1):.3f}")
print()
print("gauss max over 18 =", round(max(g),4))
print("recon max over 18 =", round(max(rc),4))
# 3-seed means per k for the text
agg=collections.defaultdict(lambda: collections.defaultdict(list))
for seed,r in rows:
    k=r["k"]
    for s in ("gauss","raw","white"): agg[k][s].append(r["gen"][s]["frac_single_component"])
    agg[k]["recon"].append(r["recon_val"]["frac_single_component"])
print()
print("k: gauss / recon  (3-seed means)")
for k in sorted(agg):
    print(f"  k={k:2d}: gauss {np.mean(agg[k]['gauss']):.3f}  recon {np.mean(agg[k]['recon']):.3f}  raw {np.mean(agg[k]['raw']):.3f}  white {np.mean(agg[k]['white']):.3f}")
