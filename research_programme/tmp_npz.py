import numpy as np
d=np.load("data/populations_s0.npz",allow_pickle=True)
ks=list(d.keys())
print("n keys",len(ks))
print(ks[:14])
for k in ks[:6]:
    a=d[k]
    print(k, a.shape, a.dtype, "sum", int(a.sum()))
