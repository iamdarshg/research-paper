p="gd/topo_figures.py"
s=open(p,encoding="utf-8").read()
import re
for m in re.finditer(r"ks, cells\s*=\s*_census_index\(d\)", s):
    ln=s[:m.start()].count("\n")+1
    print("line",ln,":",repr(s[max(0,m.start()-200):m.start()+60]))
