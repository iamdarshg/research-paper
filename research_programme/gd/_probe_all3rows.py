import json

d = json.load(open("data/connectivity_all3.json"))
print("top keys", list(d.keys()))
print("res", d.get("res"), "nsamp", d.get("nsamp"), "seeds", d.get("seeds"))
print("n rows", len(d["rows"]))
for r in d["rows"]:
    print("row k=%s seed=%s keys=%s" % (r.get("k"), r.get("seed"), sorted(r.keys())))
print()
for r in d["rows"]:
    m = r["gen"]["mean"]
    print("k=%-3s mean: n=%s ncomp_mean=%.6f frac_single=%.6f empty=%.6f largest_frac_mean=%.4f debris=%.4f" % (
        r["k"], m["n"], m["ncomp_mean"], m["frac_single_component"], m["empty_frac"],
        m["largest_frac_mean"], m["debris_per_sample"]))
print()
print("=== any seeds/aggregation note in file? ===")
for k in d:
    if k not in ("rows", "reference"):
        print(k, "->", json.dumps(d[k])[:400])