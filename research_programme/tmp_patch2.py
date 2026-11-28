p="gd/topo_figures.py"
s=open(p,encoding="utf-8").read()
old="""    ks, cells = _census_index(d)"""
assert s.count(old)==1, s.count(old)
s=s.replace(old,"""    ks, cells, stds = _census_index(d)""")
# in tables(), also switch to the 3-seed file if available
old2='''    d = load("connectivity.json")
    if not d:
        return
    ks, cells, stds = _census_index(d)'''
assert s.count(old2)==1
open(p,"w",encoding="utf-8").write(s)
print("patched")
