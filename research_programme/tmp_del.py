import json
d=json.load(open("data/topo_stats.json"))
pa=d["projection_deletion"]["per_arm"]
print(f'{"arm":24s} {"n":>4s} {"meanDel":>8s} {"p95Del":>8s} {"fr>10%":>7s} {"fr>=1sub":>8s} {"bboxfill":>8s}')
for k,v in pa.items():
    print(f'{k:24s} {v["n"]:4d} {v["mean_deleted_frac"]:8.3f} {v["p95_deleted_frac"]:8.3f} {v["frac_samples_losing_gt10pct"]:7.3f} {v["frac_with_ge1_substantial"]:8.3f} {v["second_component_median_bbox_fill"]:8.3f}')
