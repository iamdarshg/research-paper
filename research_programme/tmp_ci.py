import json,numpy as np
d=json.load(open("data/oracle_ci.json"))
print("draws/cell:",d["draws"],"nsamp:",d["nsamp"])
print(f"{'k':>3} {'seed':>4} {'A_mean':>7} {'A_sd':>6} {'A_min':>6} {'A_max':>6} {'A_p95':>6}")
rows=d["rows"]
for r in rows:
    a=r["A_posterior"]
    print(f"{r['k']:>3} {r['seed']:>4} {a['mean']:>7.3f} {a['sd']:>6.3f} {a['min']:>6.3f} {a['max']:>6.3f} {a['p95']:>6.3f}")
ks=sorted({r["k"] for r in rows})
print("\nper-k mean of cell A means:")
for k in ks:
    v=[r["A_posterior"]["mean"] for r in rows if r["k"]==k]
    allv=[x for r in rows if r["k"]==k for x in r["A_posterior"]["values"]]
    print(f"  k={k:>3}  cellmean {np.mean(v):.3f}  sd_across_cells {np.std(v,ddof=1):.3f}  all-draw mean {np.mean(allv):.3f} max {np.max(allv):.3f}")
print("\npooled A  mean %.4f sd %.4f min %.4f max %.4f"%(d["pooled_A"]["mean"],d["pooled_A"]["sd"],d["pooled_A"]["min"],d["pooled_A"]["max"]))
print("ceiling:",d["per_cell_mean_max"])
# binomial noise reference for n=128
print("\nbinomial sd at p=0.56,n=128: %.3f"%np.sqrt(0.56*0.44/128))
