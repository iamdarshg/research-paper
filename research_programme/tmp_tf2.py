s=open("gd/topo_figures.py",encoding="utf-8").read()
for kw in ["def _census_index","def _corpus_val","connectivity.json"]:
    i=s.find(kw)
    print("="*15,kw,"at",i)
    if i>0: print(s[i:i+900])
