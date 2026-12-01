import json, os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

d = json.load(open("data/connectivity_all3.json"))
print("res", d["res"], "nsamp", d["nsamp"], "seeds", d["seeds"])
for r in d["rows"]:
    print("k=%s seed=%s arms=%s" % (r["k"], r["seed"], sorted(r["gen"].keys())))
print()
print("%-4s %-10s %14s %14s %14s" % ("k", "arm", "frac_single", "empty_frac", "ncomp_mean"))
for r in d["rows"]:
    for arm in ("mean", "gauss", "raw", "white"):
        v = r["gen"][arm]
        print("%-4s %-10s %14.8f %14.8f %14.6f" % (
            r["k"], arm, v["frac_single_component"], v["empty_frac"], v["ncomp_mean"]))
print()
print("== repair_all rows ==")
rep = json.load(open("data/repair_all.json"))
for row in rep["rows"]:
    print("%-22s before=%.6f after=%.6f volmed=%.6f lose20=%.4f" % (
        row["arm"], row["before"]["frac_single"], row["after"]["frac_single"],
        row["vol_retained_median"], row["frac_lose_gt20pct_volume"]))
