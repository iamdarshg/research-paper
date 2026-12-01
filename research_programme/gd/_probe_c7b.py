import json

t = json.load(open("data/topo_stats.json"))
da = t["descriptor_invariance_audit"]
print("va keys:", sorted(da.keys()))
print("peek:", da["peek_before_measuring_verified"], "verdict:", da["instrument_verdict"])
print("collision:", da["qd_cell_collision_rate"])
print("n per_arm:", len(da["per_arm"]))
print()
print("%-24s %4s %8s %s" % ("arm", "n", "frac_id", "per_descriptor_n_changed"))
tot_changed = 0
for k in sorted(da["per_arm"]):
    v = da["per_arm"][k]
    s = sum(v["per_descriptor_n_changed"].values())
    tot_changed += s
    print("%-24s %4d %8.4f sum_changed=%d  %s" % (k, v["n"], v["frac_descriptor_identical"], s,
                                                 v["per_descriptor_n_changed"]))
print("total changed descriptor-instances:", tot_changed)
print()
print("=== blindness block ===")
b = t.get("blindness")
print(json.dumps(b, indent=1)[:3000])