import json, numpy as np
d=json.load(open("data/connectivity_s12.json"))
print("keys:",list(d.keys()),"rows:",len(d["rows"]))
ref=d["reference"]["corpus_val"]; print("corpus_val frac_single:",ref["frac_single_component"])
import collections
agg=collections.defaultdict(lambda: collections.defaultdict(list))
for r in d["rows"]:
    k=r["k"]
    agg[k]["recon"].append(r["recon_val"]["frac_single_component"])
    for s in ("mean","gauss","raw","white"):
        agg[k][s].append(r["gen"][s]["frac_single_component"])
print(f'{"k":>3s} {"recon":>16s} {"gauss":>16s} {"raw":>16s} {"white":>16s}')
for k in sorted(agg):
    row=[]
    for s in ("recon","gauss","raw","white"):
        a=np.array(agg[k][s]); row.append(f"{a.mean():.3f}±{a.std(ddof=1):.3f}")
    print(f"{k:3d} "+" ".join(f"{c:>16s}" for c in row))
