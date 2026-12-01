import json

d = json.load(open("data/connectivity_s12.json"))
print("keys", list(d.keys())[:12])
print("res", d.get("res"), "nsamp", d.get("nsamp"), "seeds", d.get("seeds"))
rows = d["rows"]
print("n rows", len(rows))
print("row0 keys", sorted(rows[0].keys()), "k", rows[0]["k"], "seed", rows[0]["seed"])

print()
print("=== per-seed mean-arm frac_single (this should be 0 or 1 per seed) ===")
per = {}
for r in rows:
    if "gen" in r and "mean" in r["gen"]:
        per.setdefault(int(r["k"]), {})[r["seed"]] = r["gen"]["mean"]["frac_single_component"]
for k in sorted(per):
    v = per[k]
    vals = [v.get(s) for s in (0, 1, 2)]
    m = sum(x for x in vals if x is not None) / len([x for x in vals if x is not None])
    print("k=%-3d seed0=%s seed1=%s seed2=%s  mean_of_3=%.9f  n_field=%s" % (
        k, vals[0], vals[1], vals[2], m,
        rows[[i for i, r in enumerate(rows) if r["k"] == k and r["seed"] == 0][0]]["gen"]["mean"]["n"]))

print()
print("=== does all3 == mean(seed0,1,2)? ===")
a3 = json.load(open("data/connectivity_all3.json"))
worst = 0.0
for r in a3["rows"]:
    k = int(r["k"])
    for arm, v in r["gen"].items():
        vals = [per.get(k, {}).get(s) for s in (0, 1, 2)]
        # need per-arm not just mean; recompute from rows
        got = v["frac_single_component"]
        sv = [rr["gen"][arm]["frac_single_component"] for rr in rows if int(rr["k"]) == k]
        exp = sum(sv) / len(sv)
        dd = abs(got - exp)
        worst = max(worst, dd)
        tag = "MATCH" if dd < 5e-7 else "DIFF %.6f" % dd
        print("k=%-3s %-6s all3=%.6f mean_of_seeds=%.6f nseed=%d %s" % (k, arm, got, exp, len(sv), tag))
print("worst delta = %.3e" % worst)