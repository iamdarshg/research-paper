import numpy as np, sys, json
sys.path.insert(0,".")
from gd import grammar
st=json.load(open("data/grammar_marginals.json"))
vox = grammar.grammar_sampler(st, 24, seed=0, res=32)
flat = vox.reshape(24,-1)
occ = flat.mean(1)
# connectivity
from scipy import ndimage
CONN=np.ones((3,3,3))
nc=[ndimage.label(v>0.5,structure=CONN)[1] for v in vox]
uniq=len({r.tobytes() for r in flat.astype(np.uint8)})
print("n=24 occ mean %.4f min %.4f max %.4f  (corpus 0.0303)"%(occ.mean(),occ.min(),occ.max()))
print("ncomp mean %.2f  all-single %d/24"%(np.mean(nc), sum(1 for c in nc if c==1)))
print("distinct %d/24"%uniq)
# achieved vs target
tg=[]
for i in range(24):
    pass
print("marginal occ_range:", st.get("occ_range"))
