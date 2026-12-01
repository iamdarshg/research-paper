import json

root = json.load(open("data/descriptor_ablation.json"))
a = root["arms"]
print("n_arrays", a["n_arrays"], "n_samples", a["n_samples"])
print("post_reduction_names", root["post_reduction_names"])
print("pre_reduction_names", root["pre_reduction_names"])
print("per_arm count", len(a["per_arm"]))
print()
for cond in ("shipped", "no_reduction"):
    print("==== %s ====" % cond)
    moving = []
    for name in root["post_reduction_names"]:
        e = a[cond][name]
        flag = "MOVE" if e["frac_identical"] < 1.0 else "IDENT"
        print("%-12s mean=%12.6f max=%12.6f frac_ident=%.6f n=%s %s" % (
            name, e["mean_abs_delta"], e["max_abs_delta"], e["frac_identical"],
            e["n_samples"], flag))
        if e["frac_identical"] < 1.0:
            moving.append(name)
    print("moving %d/%d -> %s" % (len(moving), len(root["post_reduction_names"]), moving))
    print()

print("==== synthetic moving counts ====")
for res, blk in root["synthetic"].items():
    for cond in ("shipped", "no_reduction"):
        sub = blk[cond]
        cnt = sum(1 for n in root["post_reduction_names"] if sub[n]["frac_identical"] < 1.0)
        print("%-6s %-13s moving %d/%d  n_input=%s n_frag=%s" % (
            res, cond, cnt, len(root["post_reduction_names"]),
            blk.get("n_input"), blk.get("n_fragmented")))
print()
print("==== per_arm structure sample ====")
pa = a["per_arm"]
k0 = sorted(pa.keys())[0]
print("arm", k0)
print(json.dumps(pa[k0], indent=1)[:2500])