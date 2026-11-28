import numpy as np,json
d=np.load("data/populations_s0.npz",allow_pickle=True)
def ncomp_many(vox):
    from scipy import ndimage
    C=np.ones((3,3,3),bool)
    out=[]
    for v in vox:
        if v.sum()==0: out.append(0); continue
        _,n=ndimage.label(v>0,structure=C); out.append(n)
    return np.array(out)
res={}
for arm in ("mean","gauss","raw","white"):
    sib=[];volr=[]
    for k in (2,4,8,16,32,64):
        key=f"res32_k{k}_s0_{arm}"
        v=np.asarray(d[key],np.uint8)
        if v.ndim==5: v=v[:,0]
        sib.append((ncomp_many(v)==1).mean())
    res[arm]=sib
    print(arm, " ".join("%.3f"%x for x in sib), "mean %.3f"%np.mean(sib))
# diverse-only check for the constant emitter argument
print("\ndistinct-array counts for constant arm:")
for k in (2,4,8,16,32,64):
    v=np.asarray(d[f"res32_k{k}_s0_mean"],np.uint8)
    if v.ndim==5: v=v[:,0]
    print(" k=%2d distinct %d/128"%(k,len({x.tobytes() for x in v})))
