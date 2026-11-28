p="gd/topo_figures.py"
s=open(p,encoding="utf-8").read()
s=s.replace('d = load("connectivity.json")\n    if d:\n        ks, cells = _census_index(d)',
            'd = load("connectivity_all3.json") or load("connectivity.json")\n    if d:\n        ks, cells, stds = _census_index(d)')
open(p,"w",encoding="utf-8").write(s)
print("remaining 2-tuple unpacks:", s.count("ks, cells = _census_index"))
