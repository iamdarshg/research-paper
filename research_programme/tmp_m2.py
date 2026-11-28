import json,numpy as np
d=json.load(open("data/connectivity_all3.json"))
rows=sorted(d["rows"],key=lambda r:r["k"])
ks=np.array([r["k"] for r in rows],float)
def arm(a): return np.array([r["gen"][a]["frac_single_component"] for r in sorted(d["rows"],key=lambda r:r["k"])],float)
def armr(a): return np.array([r[a]["frac_single_component"] for r in sorted(d["rows"],key=lambda r:r["k"])],float)
from scipy import stats as st
print("k        "," ".join("%5d"%k for k in ks))
for name,v in [("recon",armr("recon_val")),("gauss",arm("gauss")),("raw",arm("raw")),("white",arm("white")),("mean",arm("mean"))]:
    rho=st.spearmanr(ks,v); pe=st.pearsonr(np.log2(ks),v)
    print("%-8s"%name," ".join("%5.3f"%x for x in v),
          " | pearson(log2k) %+.3f p=%.3f | spearman %+.3f p=%.3f"%(pe.statistic,pe.pvalue,rho.statistic,rho.pvalue))
# variance decomposition for recon connectivity using per-seed files
s0=json.load(open("data/connectivity.json"))
s12=json.load(open("data/connectivity_s12.json"))
per={}
for r in s0["rows"]:
    per.setdefault(r["k"],{})[0]=r["recon_val"]["frac_single_component"]
for r in s12["rows"]:
    per.setdefault(r["k"],{})[r["seed"]]=r["recon_val"]["frac_single_component"]
tot=[];within=[]
for k,v in sorted(per.items()):
    xs=np.array([v[s] for s in sorted(v)])
    tot.extend(xs); within.append(xs.var(ddof=0))
    print("recon k=%2d seeds"%k, " ".join("%.3f"%x for x in xs), " spread %.3f"%(xs.max()-xs.min()))
tot=np.array(tot)
print("TOTAL var %.4f  mean within-k var %.4f  => within share %.1f%%"%(tot.var(ddof=0),np.mean(within),100*np.mean(within)/tot.var(ddof=0)))
# same for recon IoU
ious={}
for r in s0.get("rows",[]): pass
