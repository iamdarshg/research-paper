import json

d = json.load(open("connectivity.json", encoding="utf-8"))
print("res=%s nsamp=%s" % (d["res"], d["nsamp"]))
print("corpus_val frac_single=%.4f occ=%.5f n=%d"
      % (d["reference"]["corpus_val"]["frac_single_component"],
         d["reference"]["corpus_val"]["occ_mean"], d["reference"]["corpus_val"]["n"]))
print("\n%-4s %-5s %-9s %-9s | %s" % ("k", "seed", "recon_val", "recon_tr", "gen: mean/gauss/raw/white"))
for r in d["rows"]:
    g = r["gen"]
    cells = []
    for m in ("mean", "gauss", "raw", "white"):
        v = g.get(m)
        cells.append("%.3f" % v["frac_single_component"] if v else "--")
    print("%-4s %-5s %-9.3f %-9.3f | %s"
          % (r["k"], r["seed"], r["recon_val"]["frac_single_component"],
             r["recon_train"]["frac_single_component"], " / ".join(cells)))
print("\nn rows:", len(d["rows"]), " k values:", sorted({r["k"] for r in d["rows"]}))
print("seeds:", sorted({r["seed"] for r in d["rows"]}))
print("\ngauss detail for one cluster:")
r = d["rows"][0]
print(json.dumps(r["gen"]["gauss"], indent=1))