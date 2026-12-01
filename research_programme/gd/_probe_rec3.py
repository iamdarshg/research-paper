import json

ty = json.load(open("data/topo_yield.json"))
conn = json.load(open("data/connectivity_all3.json"))
rep = json.load(open("data/repair_all.json"))

print("definition:", json.dumps(ty["definition"])[:900])
print("corpus:", json.dumps(ty["corpus"])[:600])
print()
C = {}
for r in conn["rows"]:
    for arm, v in r["gen"].items():
        C[(int(r["k"]), arm)] = v["frac_single_component"]
R = {}
for row in rep["rows"]:
    p = row["arm"].split("_")
    R[(int(p[1][1:]), p[-1])] = row["before"]["frac_single"]

print("%-28s %10s %10s %10s %10s" % ("tag", "rec", "pop", "conn_all3", "repair_bef"))
worst = 0.0
for row in ty["record_vs_archive"]["rows"]:
    p = row["tag"].split("_")
    k, arm = int(p[1][1:]), p[-1]
    a, b = row["rec_frac_single"], row["pop_frac_single"]
    c, d = C.get((k, arm)), R.get((k, arm))
    d1 = abs(a - c) if c is not None else None
    worst = max(worst, d1 or 0)
    print("%-28s %10.6f %10.6f %10s %10s   |rec-conn|=%s" % (
        row["tag"], a, b, "%.6f" % c if c is not None else "-",
        "%.6f" % d if d is not None else "-",
        "%.6f" % d1 if d1 is not None else "-"))
print()
print("max |rec - connectivity_all3| = %.6f" % worst)
print("declared d_frac_single_max  = %.6f" % ty["record_vs_archive"]["d_frac_single_max"])