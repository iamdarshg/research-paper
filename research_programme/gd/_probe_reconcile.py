import json

conn = json.load(open("data/connectivity_all3.json"))
rep = json.load(open("data/repair_all.json"))
ty = json.load(open("data/topo_yield.json"))

C = {}
for r in conn["rows"]:
    for arm, v in r["gen"].items():
        C[(int(r["k"]), arm)] = v["frac_single_component"]

R = {}
for row in rep["rows"]:
    # tag like res32_k2_s0_mean
    parts = row["arm"].split("_")
    k = int(parts[1][1:])
    arm = parts[-1]
    R[(k, arm)] = row["before"]["frac_single"]

T = {}
for tag, v in ty["joint"].items():
    parts = tag.split("_")
    k = int(parts[1][1:])
    arm = parts[-1]
    T[(k, arm)] = v["frac_single"]

print("%-4s %-7s %12s %12s %12s  %s" % ("k", "arm", "connectivity", "repair(bef)", "topo_yield", "agree"))
bad = []
for k in (2, 4, 8, 16, 32, 64):
    for arm in ("mean", "gauss", "raw", "white"):
        a, b, c = C.get((k, arm)), R.get((k, arm)), T.get((k, arm))
        ok = (a == b == c)
        if not ok:
            bad.append((k, arm, a, b, c))
        print("%-4d %-7s %12.6f %12.6f %12.6f  %s" % (k, arm, a, b, c, "OK" if ok else "MISMATCH"))

print()
print("MISMATCHES: %d of 24" % len(bad))
for k, arm, a, b, c in bad:
    print("  k=%-3d %-6s conn=%.6f repair=%.6f topo_yield=%.6f  delta(conn-repair)=%+.6f" % (
        k, arm, a, b, c, a - b))

print()
print("== per-width mean over arms, each artefact ==")
for name, D in (("connectivity", C), ("repair", R), ("topo_yield", T)):
    for arm in ("mean", "gauss", "raw", "white"):
        vals = [D[(k, arm)] for k in (2, 4, 8, 16, 32, 64)]
        print("%-13s %-6s %s  mean=%.6f" % (name, arm, " ".join("%.4f" % v for v in vals),
                                            sum(vals) / 6.0))
    print()

print("== record_vs_archive declared spread ==")
print(json.dumps({k: ty["record_vs_archive"][k] for k in
                  ("n_compared", "d_frac_single_mean", "d_frac_single_max")}, indent=1))