import json
d=json.load(open("data/repair_all.json"))
for s in ("gauss","white","raw"):
    rr=[r for r in d["rows"] if r["arm"].endswith("_"+s)]
    rr.sort(key=lambda r:int(r["arm"].split("_k")[1].split("_")[0]))
    print(s,"vol_med:", " ".join("%.3f"%r["vol_retained_median"] for r in rr))
    print(s,"iou_min:", " ".join("%.3f"%r["iou_identity_min"] for r in rr))
    print(s,"iou_mean:"," ".join("%.3f"%r["iou_identity_mean"] for r in rr))
