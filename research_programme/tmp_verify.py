import json,numpy as np
d=json.load(open("data/repair_all.json"))
rows=[r for r in d["rows"]]
print("=== values quoted in Table 4 vs artefact ===")
for s in ("mean","gauss","raw","white"):
    rr=[r for r in rows if r["arm"].endswith("_"+s)]
    b=np.mean([r["before"]["frac_single"] for r in rr])
    a=np.mean([r["after"]["frac_single"] for r in rr])
    ne=np.mean([1-r["before"]["empty_frac"] for r in rr])
    vm=np.mean([r["vol_retained_median"] for r in rr])
    vw=min(r["vol_retained_min"] for r in rr)
    im=np.mean([r["iou_identity_mean"] for r in rr])
    iw=min(r["iou_identity_min"] for r in rr)
    lm=max(r["frac_lose_gt20pct_volume"] for r in rr)
    print(f"{s:6s} before {b:.3f} after {a:.3f} 1-empty {ne:.3f} vol {vm:.3f}/{vw:.3f} iou {im:.3f}/{iw:.3f} lose {lm:.2f}")
print()
print("raw k=64 detail:", [ (r['arm'],round(r['vol_retained_median'],3),round(r['frac_lose_gt20pct_volume'],3)) for r in rows if r['arm']=='res32_k64_s0_raw'])
