s=open("gd/desc_topo.py",encoding="utf-8").read()
import re
# show exact anchors
for pat in ["b = np.asarray(v) > 0.5", 'd["label_fill"]', 'return [\n        "n_comp_top"']:
    i=s.find(pat)
    print("PAT",repr(pat),"at",i)
    if i>=0:
        print(repr(s[i-60:i+200]))
    print("---")
