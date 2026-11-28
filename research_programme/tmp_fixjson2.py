import json,os
# The corpus reference was ALREADY a fraction (it is computed from the corpus array with a
# correct denominator), so the sweep above over-corrected it. Restore the measured value.
CORPUS_OCC=0.029975
for fn in ("connectivity.json","connectivity_s12.json","connectivity_all3.json"):
    p=os.path.join("data",fn); d=json.load(open(p))
    ref=d.setdefault("reference",{})
    for key in ("corpus_val","corpus_train"):
        if key in ref and "occ_mean" in ref[key]:
            ref[key]["occ_mean"]=CORPUS_OCC
            ref[key].pop("_occ_mean_units",None)
    json.dump(d,open(p,"w"),indent=1)
    print(fn,"->",ref.get("corpus_val",{}).get("occ_mean"))

# sanity: gen rows should now be fractions near 0.02-0.03
d=json.load(open("data/connectivity_all3.json"))
for r in d["rows"]:
    g=r["gen"]
    print("k=%2d"%r["k"], " ".join("%s %.4f"%(a,g[a]["occ_mean"]) for a in ("mean","gauss","raw","white")),
          "| corpus", d["reference"]["corpus_val"]["occ_mean"])
