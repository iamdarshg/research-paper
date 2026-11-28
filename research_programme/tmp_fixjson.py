import json,numpy as np,os
# (1) occ_mean in the census JSONs is a voxel count; recover the fraction exactly.
def fix_occ(d,res):
    denom=float(res**3)
    def walk(node):
        if isinstance(node,dict):
            if "occ_mean" in node and "voxels_mean" not in node:
                # reported value was mean voxel count; convert
                node["occ_mean"]=node["occ_mean"]/denom
                node["_occ_mean_units"]="fraction (patched from voxel count; reviewer M1/M9)"
            for v in node.values(): walk(v)
        elif isinstance(node,list):
            for v in node: walk(v)
    walk(d); return d

for fn,res in [("connectivity.json",32),("connectivity_s12.json",32),("connectivity_all3.json",32)]:
    p=os.path.join("data",fn)
    if not os.path.exists(p): print("missing",fn); continue
    d=json.load(open(p))
    d=fix_occ(d,res)
    json.dump(d,open(p,"w"),indent=1)
    print("patched",fn)

# reference block: corpus occ was already a fraction, restore it if we divided it
for fn in ("connectivity.json","connectivity_s12.json","connectivity_all3.json"):
    p=os.path.join("data",fn); d=json.load(open(p))
    ref=d.get("reference",{}).get("corpus_val",{})
    print(fn,"corpus occ_mean now",ref.get("occ_mean"))
